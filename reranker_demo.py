import time

from sentence_transformers import CrossEncoder


MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def main():

    print("=" * 60)
    print("CROSS-ENCODER RERANKING DEMO")
    print("=" * 60)

    print("\nLoading cross-encoder model...")

    start = time.perf_counter()

    model = CrossEncoder(
        MODEL_NAME,
        device="cpu",
        max_length=512
    )

    load_time = time.perf_counter() - start

    print("Model loaded successfully.")

    print(
        f"Model loading time: {load_time:.4f} seconds"
    )

    question = (
        "What programming languages does "
        "the candidate know?"
    )

    documents = [
        "Built React and SQL functionality.",
        "Programming: Python, Java, JavaScript, SQL.",
        "Completed an MSc in Data Science.",
        "Validated banking transactions using SQL.",
        "Implemented Docker containerisation."
    ]

    pairs = [
        (question, document)
        for document in documents
    ]

    print("\nQuestion:", question)

    print("\nORIGINAL DOCUMENTS")

    for index, document in enumerate(
        documents,
        start=1
    ):

        print(f"{index}. {document}")

    start = time.perf_counter()

    scores = model.predict(
        pairs,
        batch_size=4,
        show_progress_bar=False
    )

    elapsed = time.perf_counter() - start

    results = [
        {
            "document": document,
            "score": float(score)
        }
        for document, score in zip(
            documents,
            scores
        )
    ]

    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    print("\n" + "=" * 60)
    print("RERANKED RESULTS")
    print("=" * 60)

    for rank, result in enumerate(
        results,
        start=1
    ):

        print(f"\nRank: {rank}")

        print(
            f"Relevance score: "
            f"{result['score']:.4f}"
        )

        print("Content:", result["document"])

    print(
        f"\nReranking latency: "
        f"{elapsed * 1000:.4f} ms"
    )


if __name__ == "__main__":

    main()