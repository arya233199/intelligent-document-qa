
import faiss
import numpy as np
import json

from pathlib import Path

class VectorStore:

    # ---------------------------------
    # STEP 1: Initialise VectorStore
    # ---------------------------------

    def __init__(self, dimension):

        if dimension <= 0:
            raise ValueError(
                "Dimension must be greater than zero."
            )

        self.dimension = dimension

        self.index = faiss.IndexFlatIP(dimension)

        self.metadata = []

    # ---------------------------------
    # STEP 2: Add vectors and metadata
    # ---------------------------------

    def add(self, embeddings, metadata):

        vectors = np.array(
            embeddings,
            dtype=np.float32,
            copy=True
        )

        if vectors.ndim != 2:
            raise ValueError(
                "Embeddings must be a 2D array."
            )

        if vectors.shape[1] != self.dimension:
            raise ValueError(
                "Embedding dimension mismatch."
            )

        if len(vectors) != len(metadata):
            raise ValueError(
                "Vector and metadata count mismatch."
            )

        if not np.isfinite(vectors).all():
            raise ValueError(
                "Embeddings contain invalid values."
            )

        if len(vectors) == 0:
            return

        if np.any(
            np.linalg.norm(vectors, axis=1) == 0
        ):
            raise ValueError(
                "Zero vectors cannot be normalised."
            )

        # Normalise vectors for cosine similarity
        faiss.normalize_L2(vectors)

        self.index.add(vectors)

        self.metadata.extend(
            dict(record) for record in metadata
        )

    # ---------------------------------
    # STEP 3: Search for similar vectors
    # ---------------------------------

    def search(self, query_embedding, top_k=3):

        if top_k <= 0:
            raise ValueError(
                "Top-K must be greater than zero."
            )

        if self.count() == 0:
            return []

        query = np.array(
            query_embedding,
            dtype=np.float32,
            copy=True
        )

        if query.ndim == 1:
            query = query.reshape(1, -1)

        if query.shape != (1, self.dimension):
            raise ValueError(
                "Query dimension mismatch."
            )

        if not np.isfinite(query).all():
            raise ValueError(
                "Query contains invalid values."
            )

        if np.linalg.norm(query) == 0:
            raise ValueError(
                "Query cannot be a zero vector."
            )

        faiss.normalize_L2(query)

        top_k = min(
            top_k,
            self.count()
        )

        scores, indices = self.index.search(
            query,
            top_k
        )

        results = []

        for score, vector_id in zip(
            scores[0],
            indices[0]
        ):

            if vector_id == -1:
                continue

            result = self.metadata[
                int(vector_id)
            ].copy()

            result["similarity"] = float(score)

            results.append(result)

        return results

    # ---------------------------------
    # STEP 4: Count stored vectors
    # ---------------------------------

    def count(self):

        return self.index.ntotal

    # ---------------------------------
    # STEP 5: Save VectorStore
    # ---------------------------------

    def save(self, directory):

        storage_dir = Path(directory)

        storage_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        index_path = storage_dir / "index.faiss"

        metadata_path = (
            storage_dir / "metadata.json"
        )

        if self.count() != len(self.metadata):
            raise ValueError(
                "Cannot save inconsistent VectorStore."
            )

        # Save FAISS index
        faiss.write_index(
            self.index,
            str(index_path)
        )

        # Save metadata
        with open(
            metadata_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                self.metadata,
                file,
                indent=4,
                ensure_ascii=False
            )

        print("VectorStore saved successfully.")

        print("Storage directory:", storage_dir)

        print("Saved vectors:", self.count())

    # ---------------------------------
    # STEP 6: Load VectorStore
    # ---------------------------------

    @classmethod
    def load(cls, directory):

        storage_dir = Path(directory)

        index_path = storage_dir / "index.faiss"

        metadata_path = (
            storage_dir / "metadata.json"
        )

        # Verify files exist
        if not index_path.is_file():
            raise FileNotFoundError(
                f"Index not found: {index_path}"
            )

        if not metadata_path.is_file():
            raise FileNotFoundError(
                f"Metadata not found: {metadata_path}"
            )

        # Load FAISS index
        loaded_index = faiss.read_index(
            str(index_path)
        )

        # Load metadata
        with open(
            metadata_path,
            "r",
            encoding="utf-8"
        ) as file:

            loaded_metadata = json.load(file)

        # Validate metadata structure
        if not isinstance(loaded_metadata, list):
            raise ValueError(
                "Metadata must be a list."
            )

        required_keys = {
            "chunk_id",
            "text",
            "source",
            "page_number"
        }

        for record in loaded_metadata:

            if not isinstance(record, dict):
                raise ValueError(
                    "Invalid metadata record."
                )

            if not required_keys.issubset(record):
                raise ValueError(
                    "Metadata fields are missing."
                )

        # Validate vector and metadata counts
        if loaded_index.ntotal != len(
            loaded_metadata
        ):
            raise ValueError(
                "Index and metadata count mismatch."
            )

        # Validate index type
        if not isinstance(
            loaded_index,
            faiss.IndexFlatIP
        ):
            raise ValueError(
                "Unsupported FAISS index type."
            )

        # Recover embedding dimension
        dimension = loaded_index.d

        # Create a new VectorStore object
        store = cls(dimension)

        # Restore saved data
        store.index = loaded_index

        store.metadata = loaded_metadata

        print("VectorStore loaded successfully.")

        print("Embedding dimension:", dimension)

        print("Loaded vectors:", store.count())

        return store