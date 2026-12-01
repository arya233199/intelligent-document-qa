
from sentence_transformers import SentenceTransformer


class EmbeddingEngine:

    def __init__(
        self,
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    ):

        self.model_name = model_name

        print("Loading embedding model...")

        self.model = SentenceTransformer(model_name)

        self.dimension = (
            self.model.get_sentence_embedding_dimension()
        )

        print("Model loaded successfully.")
        print("Embedding dimension:", self.dimension)

    def validate_token_length(self, text):

        tokens = self.model.tokenizer(
            text,
            add_special_tokens=True,
            truncation=False
        )

        token_count = len(tokens["input_ids"])

        max_tokens = self.model.max_seq_length

        if token_count > max_tokens:

            raise ValueError(
                f"Input contains {token_count} tokens. "
                f"Model limit is {max_tokens}."
            )

        return token_count

    def embed_documents(self, texts):

        if not texts:
            raise ValueError("No documents provided.")

        for text in texts:
            self.validate_token_length(text)

        embeddings = self.model.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True
        )

        return embeddings

    def embed_query(self, query):

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        self.validate_token_length(query)

        embedding = self.model.encode(
            query,
            normalize_embeddings=True,
            convert_to_numpy=True
        )

        return embedding


if __name__ == "__main__":

    engine = EmbeddingEngine()

    documents = [
        "I develop software using Python.",
        "I build machine learning models.",
        "Employees receive annual leave."
    ]

    document_embeddings = engine.embed_documents(documents)

    query_embedding = engine.embed_query(
        "What programming skills do you have?"
    )

    print("Document shape:", document_embeddings.shape)
    print("Query shape:", query_embedding.shape)
