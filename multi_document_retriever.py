import faiss
import numpy as np

from embeddings import EmbeddingEngine
from retriever import Retriever
from keyword_retriever import KeywordRetriever
from hybrid_retriever import HybridRetriever
from reranker import Reranker, RerankedRetriever


class InMemoryVectorStore:

    def __init__(self, embeddings, chunks):

        vectors = np.ascontiguousarray(
            embeddings,
            dtype=np.float32
        )

        if vectors.ndim != 2 or len(vectors) == 0:
            raise ValueError("Invalid embeddings.")

        if len(vectors) != len(chunks):
            raise ValueError("Metadata count mismatch.")

        faiss.normalize_L2(vectors)

        self.index = faiss.IndexFlatIP(
            vectors.shape[1]
        )

        self.index.add(vectors)

        self.metadata = list(chunks)

    def count(self):

        return self.index.ntotal

    def search(self, query_embedding, top_k=3):

        query = np.asarray(
            query_embedding,
            dtype=np.float32
        ).reshape(1, -1)

        query = np.ascontiguousarray(query)

        faiss.normalize_L2(query)

        scores, indices = self.index.search(
            query,
            min(top_k, self.count())
        )

        results = []

        for score, index in zip(
            scores[0],
            indices[0]
        ):

            if index < 0:
                continue

            results.append({
                **self.metadata[int(index)],
                "similarity": float(score)
            })

        return results


class MultiDocumentRetriever:

    def __init__(self, document_indexer):

        self.document_indexer = document_indexer

        self.manager = (
            document_indexer.document_manager
        )

        self.embedding_engine = EmbeddingEngine(
            model_name=(
                "sentence-transformers/"
                "all-MiniLM-L6-v2"
            )
        )

        self.reranker = Reranker(
            model_name=(
                "cross-encoder/"
                "ms-marco-MiniLM-L-6-v2"
            ),
            batch_size=4,
            max_length=512,
            device="cpu"
        )

        self.cache = {}

        self.chunks = []

        self.embeddings = None

        self.signature = None

        self.refresh()

    def get_signature(self):

        return tuple(sorted(
            (
                document["document_id"],
                document["sha256"]
            )
            for document in
            self.manager.list_documents()
        ))

    def refresh(self):

        signature = self.get_signature()

        if signature == self.signature:
            return

        print("Refreshing document index...")

        chunks = (
            self.document_indexer.index_all_documents()
        )

        embeddings = None

        if chunks:

            embeddings = np.asarray(
                self.embedding_engine.embed_documents(
                    [chunk["text"] for chunk in chunks]
                ),
                dtype=np.float32
            )

        self.chunks = chunks

        self.embeddings = embeddings

        self.signature = signature

        self.cache.clear()

        print("Indexed chunks:", len(self.chunks))

    def get_retriever(self, document_ids=None):

        self.refresh()

        available_ids = {
            document["document_id"]
            for document in
            self.manager.list_documents()
        }

        if document_ids is None:

            selected_ids = available_ids

        else:

            selected_ids = set(document_ids)

            if not selected_ids <= available_ids:
                raise ValueError("Unknown document ID.")

        if not selected_ids:
            raise ValueError("No documents selected.")

        cache_key = tuple(sorted(selected_ids))

        if cache_key in self.cache:

            return self.cache[cache_key]

        positions = [
            index
            for index, chunk in enumerate(self.chunks)
            if chunk["document_id"] in selected_ids
        ]

        if not positions:
            raise ValueError("No searchable text found.")

        selected_chunks = [
            self.chunks[index]
            for index in positions
        ]

        selected_embeddings = (
            self.embeddings[positions].copy()
        )

        vector_store = InMemoryVectorStore(
            selected_embeddings,
            selected_chunks
        )

        semantic = Retriever(
            self.embedding_engine,
            vector_store
        )

        keyword = KeywordRetriever(
            selected_chunks,
            k1=1.5,
            b=0.75
        )

        candidate_k = min(
            10,
            len(selected_chunks)
        )

        hybrid = HybridRetriever(
            semantic_retriever=semantic,
            keyword_retriever=keyword,
            candidate_k=candidate_k,
            rrf_k=60,
            semantic_weight=0.5,
            remove_stop_words=False
        )

        retriever = RerankedRetriever(
            retriever=hybrid,
            reranker=self.reranker,
            candidate_k=candidate_k
        )

        # Bound the number of cached scoped indexes.

        if len(self.cache) >= 8:

            oldest_key = next(iter(self.cache))

            del self.cache[oldest_key]

        self.cache[cache_key] = retriever

        return retriever

    def retrieve(
        self,
        question,
        top_k=3,
        document_ids=None
    ):

        retriever = self.get_retriever(
            document_ids
        )

        return retriever.retrieve(
            question,
            top_k=top_k
        )