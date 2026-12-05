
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

from retrieval_comparison import (
    DATASET,
    K_VALUES,
    REPETITIONS,
    WARMUP_RUNS,
    FilteredKeywordRetriever,
    validate_dataset,
    evaluate_retriever,
    print_comparison
)


BASE_DIR = Path(__file__).resolve().parent

REPORT_DIR = BASE_DIR / "evaluation_results"

RRF_K = 60

CANDIDATE_K = 10


# ==========================================
# HYBRID CONFIGURATIONS
# ==========================================

HYBRID_CONFIGURATIONS = [
    {
        "name": "D - Hybrid Raw",
        "semantic_weight": 0.5,
        "remove_stop_words": False
    },
    {
        "name": "E - Hybrid Filtered",
        "semantic_weight": 0.5,
        "remove_stop_words": True
    },
    {
        "name": "F - Semantic Heavy",
        "semantic_weight": 0.7,
        "remove_stop_words": True
    },
    {
        "name": "G - Keyword Heavy",
        "semantic_weight": 0.3,
        "remove_stop_words": True
    },
    {
        "name": "H - Keyword Dominant",
        "semantic_weight": 0.1,
        "remove_stop_words": True
    }
]


# ==========================================
# SELECT BEST CONFIGURATION
# ==========================================

def select_best_configuration(results):

    ranked = sorted(
        results,
        key=lambda result: (
            -result["metrics"]["3"]["hit_rate"],
            -result["metrics"]["3"]["recall"],
            -result["metrics"]["3"]["mrr"],
            -result["metrics"]["3"]["precision"],
            result["mean_latency_ms"]
        )
    )

    print("\n" + "=" * 70)
    print("CONFIGURATION RANKING AT K = 3")
    print("=" * 70)

    for rank, result in enumerate(
        ranked,
        start=1
    ):

        metrics = result["metrics"]["3"]

        print(
            f"\nRank {rank}: "
            f"{result['name']}"
        )

        print(
            f"Hit rate: "
            f"{metrics['hit_rate']:.4f}"
        )

        print(
            f"Recall: "
            f"{metrics['recall']:.4f}"
        )

        print(
            f"MRR: "
            f"{metrics['mrr']:.4f}"
        )

        print(
            f"Precision: "
            f"{metrics['precision']:.4f}"
        )

        print(
            f"Mean latency: "
            f"{result['mean_latency_ms']:.4f} ms"
        )

    winner = ranked[0]

    print("\n" + "=" * 70)

    print(
        "BEST OBSERVED CONFIGURATION:",
        winner["name"]
    )

    print("=" * 70)

    return winner


# ==========================================
# SAVE EXPERIMENT REPORT
# ==========================================

def save_report(results, winner):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    report_path = (
        REPORT_DIR
        / f"hybrid_evaluation_{timestamp}.json"
    )

    report = {
        "timestamp": timestamp,
        "dataset_size": len(DATASET),
        "k_values": K_VALUES,
        "rrf_k": RRF_K,
        "candidate_k": CANDIDATE_K,
        "repetitions": REPETITIONS,
        "warmup_runs": WARMUP_RUNS,
        "hybrid_configurations": (
            HYBRID_CONFIGURATIONS
        ),
        "best_observed_configuration": (
            winner["name"]
        ),
        "selection_criteria": [
            "hit_rate_at_3",
            "recall_at_3",
            "mrr_at_3",
            "precision_at_3",
            "mean_latency_ms"
        ],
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


# ==========================================
# MAIN
# ==========================================

def main():

    print("=" * 70)
    print("HYBRID RETRIEVAL EVALUATION")
    print("=" * 70)

    print("\nEvaluation questions:", len(DATASET))

    print("RRF constant:", RRF_K)

    print("Candidate depth:", CANDIDATE_K)


    # ======================================
    # INITIALISE EXISTING COMPONENTS
    # ======================================

    print("\n[1/4] Loading embedding model...")

    embedding_engine = EmbeddingEngine(
        model_name=MODEL_NAME
    )

    print("\n[2/4] Loading document index...")

    vector_store = load_or_build_index(
        embedding_engine
    )

    chunks = vector_store.metadata

    validate_dataset(chunks)

    print(
        "Available chunks:",
        len(chunks)
    )


    print("\n[3/4] Initialising retrievers...")

    semantic_retriever = Retriever(
        embedding_engine,
        vector_store
    )

    keyword_retriever = KeywordRetriever(
        chunks,
        k1=1.5,
        b=0.75
    )

    filtered_retriever = (
        FilteredKeywordRetriever(
            keyword_retriever
        )
    )


    # ======================================
    # BASELINE CONFIGURATIONS
    # ======================================

    configurations = [
        (
            "A - Semantic",
            semantic_retriever
        ),
        (
            "B - BM25",
            keyword_retriever
        ),
        (
            "C - BM25 Filtered",
            filtered_retriever
        )
    ]


    # ======================================
    # CREATE HYBRID CONFIGURATIONS
    # ======================================

    for config in HYBRID_CONFIGURATIONS:

        hybrid = HybridRetriever(
            semantic_retriever=semantic_retriever,
            keyword_retriever=keyword_retriever,
            candidate_k=CANDIDATE_K,
            rrf_k=RRF_K,
            semantic_weight=config[
                "semantic_weight"
            ],
            remove_stop_words=config[
                "remove_stop_words"
            ]
        )

        configurations.append(
            (
                config["name"],
                hybrid
            )
        )


    # ======================================
    # RUN EXPERIMENT
    # ======================================

    print("\n[4/4] Running evaluation...")

    print(
        "Total configurations:",
        len(configurations)
    )

    results = []

    for name, retriever in configurations:

        result = evaluate_retriever(
            name,
            retriever
        )

        results.append(result)


    # ======================================
    # DISPLAY AND SAVE RESULTS
    # ======================================

    print_comparison(results)

    winner = select_best_configuration(
        results
    )

    save_report(
        results,
        winner
    )

    print("\nHYBRID EVALUATION COMPLETE!")


if __name__ == "__main__":

    main()
