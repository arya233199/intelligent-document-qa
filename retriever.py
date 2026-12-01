
from vector_store import VectorStore


class Retriever:

    def __init__(self, embedding_engine, vector_store):

        self.embedding_engine = embedding_engine
        self.vector_store = vector_store

    def retrieve(self, question, top_k=3):

        question = question.strip()

        if not question:
            raise ValueError("Question cannot be empty.")

        # Convert question into an embedding
        query_embedding = self.embedding_engine.embed_query(
            question
        )

        # Search the FAISS index
        results = self.vector_store.search(
            query_embedding,
            top_k=top_k
        )

        return results
