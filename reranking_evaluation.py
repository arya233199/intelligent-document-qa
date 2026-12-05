import json

from datetime import datetime
from pathlib import Path

from main import (
    MODEL_NAME,
    load_or_build_index
)

from embeddings import EmbeddingEngine
from retriever import Retriever
from keyword_retriever import KeywordRetriever
from hybrid_retriever import HybridRetriever

from reranker import (
    Reranker,
    RerankedRetriever
)

from retrieval_comparison import (
    DATASET,
    K_VALUES,
    validate_dataset,
    evaluate_retriever,
    print_comparison
)


BASE_DIR = Path(__file__).resolve().parent

REPORT_DIR = BASE_DIR / "evaluation_results"

RERANKER_MODEL = (
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

CANDIDATE_K = 10

RRF_K = 60

SEMANTIC_WEIGHT = 0.5

REMOVE_STOP_WORDS = False


def print_improvements(results):

    comparisons = [
        (0, 3),
        (1, 4),
        (2, 5)
    ]

    print("\n" + "=" * 70)
    print("RERANKING IMPACT AT K = 3")
    print("=" * 70)

    for before_index, after_index in comparisons:

        before = results[before_index]

        after = results[after_index]

        before_metrics = before["metrics"]["3"]

        after_metrics = after["metrics"]["3"]

        print(
            f"\n{before['name']} "
            f"vs {after['name']}"
        )

        for metric in [
            "precision",
            "recall",
            "mrr",
            "hit_rate"
        ]:

            old = before_metrics[metric]

            new = after_metrics[metric]

            change = new - old

            print(
                f"{metric}: "
                f"{old:.4f} -> {new:.4f} "
                f"({change:+.4f})"
            )

        old_latency = before["mean_latency_ms"]

        new_latency = after["mean_latency_ms"]

        additional_latency = (
            new_latency - old_latency
        )

        print(
            f"Additional mean latency: "
            f"{additional_latency:.4f} ms"
        )

        print("-" * 70)


def save_report(results):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    report_path = (
        REPORT_DIR
        / f"reranking_evaluation_{timestamp}.json"
    )

    report = {
        "timestamp": timestamp,
        "dataset_size": len(DATASET),
        "k_values": K_VALUES,
        "reranker_model": RERANKER_MODEL,
        "candidate_k": CANDIDATE_K,
        "rrf_k": RRF_K,
        "semantic_weight": SEMANTIC_WEIGHT,
        "remove_stop_words": REMOVE_STOP_WORDS,
        "results": results
    }

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    print("\nReport saved to:")

    print(report_path)


def main():

    print("=" * 70)
    print("CROSS-ENCODER RERANKING EVALUATION")
    print("=" * 70)

    print(
        "\nEvaluation questions:",
        len(DATASET)
    )

    print(
        "Candidate depth:",
        CANDIDATE_K
    )

    print("\n[1/5] Loading embedding model...")

    embedding_engine = EmbeddingEngine(
        model_name=MODEL_NAME
    )

    print("\n[2/5] Loading document index...")

    vector_store = load_or_build_index(
        embedding_engine
    )

    chunks = vector_store.metadata

    validate_dataset(chunks)

    print("\n[3/5] Initialising retrievers...")

    semantic = Retriever(
        embedding_engine,
        vector_store
    )

    keyword = KeywordRetriever(
        chunks,
        k1=1.5,
        b=0.75
    )

    hybrid = HybridRetriever(
        semantic_retriever=semantic,
        keyword_retriever=keyword,
        candidate_k=CANDIDATE_K,
        rrf_k=RRF_K,
        semantic_weight=SEMANTIC_WEIGHT,
        remove_stop_words=REMOVE_STOP_WORDS
    )

    print("\n[4/5] Loading cross-encoder...")

    reranker = Reranker(
        model_name=RERANKER_MODEL,
        batch_size=4,
        max_length=512,
        device="cpu"
    )

    print(
        f"Reranker loading time: "
        f"{reranker.load_time:.4f} seconds"
    )

    semantic_reranked = RerankedRetriever(
        retriever=semantic,
        reranker=reranker,
        candidate_k=CANDIDATE_K
    )

    keyword_reranked = RerankedRetriever(
        retriever=keyword,
        reranker=reranker,
        candidate_k=CANDIDATE_K
    )

    hybrid_reranked = RerankedRetriever(
        retriever=hybrid,
        reranker=reranker,
        candidate_k=CANDIDATE_K
    )

    configurations = [
        ("A - Semantic", semantic),
        ("B - BM25", keyword),
        ("C - Hybrid", hybrid),
        ("D - Semantic + Rerank", semantic_reranked),
        ("E - BM25 + Rerank", keyword_reranked),
        ("F - Hybrid + Rerank", hybrid_reranked)
    ]

    print("\n[5/5] Running evaluation...")

    results = []

    for name, retriever in configurations:

        result = evaluate_retriever(
            name,
            retriever
        )

        results.append(result)

    print_comparison(results)

    print_improvements(results)

    save_report(results)

    print("\nRERANKING EVALUATION COMPLETE!")


if __name__ == "__main__":

    main()