
import json
import math
import time

from datetime import datetime
from pathlib import Path

from main import MODEL_NAME, load_or_build_index

from embeddings import EmbeddingEngine
from retriever import Retriever
from keyword_retriever import KeywordRetriever
from hybrid_retriever import HybridRetriever
from reranker import Reranker, RerankedRetriever


BASE_DIR = Path(__file__).resolve().parent

REPORT_DIR = BASE_DIR / "evaluation_results"

CANDIDATE_K = 10

TOP_K = 3

RERANKER_MODEL = (
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)


QUESTIONS = [
    {
        "question": "Python Java JavaScript SQL",
        "answerable": True
    },
    {
        "question": "PostgreSQL pgvector",
        "answerable": True
    },
    {
        "question": "93.12%",
        "answerable": True
    },
    {
        "question": "Tristha Global",
        "answerable": True
    },
    {
        "question": (
            "What is the candidate's highest "
            "educational qualification?"
        ),
        "answerable": True
    },
    {
        "question": (
            "What accuracy did the multimodal "
            "satellite classification model achieve?"
        ),
        "answerable": True
    },
    {
        "question": (
            "Which university did the candidate "
            "attend for their master's degree?"
        ),
        "answerable": True
    },
    {
        "question": "astronaut",
        "answerable": False
    },
    {
        "question": (
            "Which medical school did the "
            "candidate attend?"
        ),
        "answerable": False
    },
    {
        "question": (
            "Where did the candidate work as "
            "a commercial airline pilot?"
        ),
        "answerable": False
    },
    {
        "question": (
            "What experience does the candidate "
            "have in Italian cooking?"
        ),
        "answerable": False
    }
]


def collect_scores(retriever):

    results = []

    for item in QUESTIONS:

        question = item["question"]

        start = time.perf_counter()

        chunks = retriever.retrieve(
            question,
            top_k=TOP_K
        )

        latency = (
            time.perf_counter() - start
        )

        scores = [
            float(chunk["reranker_score"])
            for chunk in chunks
        ]

        if not all(
            math.isfinite(score)
            for score in scores
        ):
            raise ValueError(
                "Non-finite reranker score."
            )

        top_score = max(scores) if scores else None

        result = {
            "question": question,
            "answerable": item["answerable"],
            "top_score": top_score,
            "latency_ms": latency * 1000,
            "chunks": [
                {
                    "chunk_id": chunk["chunk_id"],
                    "reranker_score": float(
                        chunk["reranker_score"]
                    )
                }
                for chunk in chunks
            ]
        }

        results.append(result)

        print("\nQuestion:", question)

        print("Answerable:", item["answerable"])

        print(
            "Top score:",
            round(top_score, 4)
            if top_score is not None
            else "No candidates"
        )

        for rank, chunk in enumerate(
            result["chunks"],
            start=1
        ):

            print(
                f"Rank {rank}: "
                f"{chunk['chunk_id']} | "
                f"{chunk['reranker_score']:.4f}"
            )

        print(
            f"Latency: {latency * 1000:.4f} ms"
        )

        print("-" * 60)

    return results


def safe_divide(numerator, denominator):

    if denominator == 0:
        return 0.0

    return numerator / denominator


def evaluate_threshold(results, threshold):

    tp = tn = fp = fn = 0

    for result in results:

        score = result["top_score"]

        predicted = (
            score is not None
            and score >= threshold
        )

        actual = result["answerable"]

        if predicted and actual:
            tp += 1

        elif not predicted and not actual:
            tn += 1

        elif predicted and not actual:
            fp += 1

        else:
            fn += 1

    precision = safe_divide(tp, tp + fp)

    recall = safe_divide(tp, tp + fn)

    specificity = safe_divide(tn, tn + fp)

    accuracy = safe_divide(
        tp + tn,
        tp + tn + fp + fn
    )

    f1 = safe_divide(
        2 * precision * recall,
        precision + recall
    )

    balanced_accuracy = (
        recall + specificity
    ) / 2

    return {
        "threshold": threshold,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "f1": f1
    }


def build_thresholds(results):

    scores = sorted({
        result["top_score"]
        for result in results
        if result["top_score"] is not None
    })

    if not scores:
        raise ValueError(
            "No relevance scores available."
        )

    thresholds = [
        scores[0] - 1.0,
        scores[-1] + 1.0,
        0.0
    ]

    for left, right in zip(
        scores,
        scores[1:]
    ):

        midpoint = (left + right) / 2

        thresholds.append(midpoint)

    return sorted(set(thresholds))


def select_threshold(metrics):

    return max(
        metrics,
        key=lambda item: (
            item["balanced_accuracy"],
            -item["fp"],
            item["f1"],
            item["threshold"]
        )
    )


def print_summary(metrics, best):

    print("\n" + "=" * 85)
    print("THRESHOLD CALIBRATION RESULTS")
    print("=" * 85)

    print(
        f"{'Threshold':>10}"
        f"{'TP':>5}"
        f"{'TN':>5}"
        f"{'FP':>5}"
        f"{'FN':>5}"
        f"{'Accuracy':>12}"
        f"{'Balanced':>12}"
        f"{'F1':>10}"
    )

    for item in metrics:

        print(
            f"{item['threshold']:>10.4f}"
            f"{item['tp']:>5}"
            f"{item['tn']:>5}"
            f"{item['fp']:>5}"
            f"{item['fn']:>5}"
            f"{item['accuracy']:>12.4f}"
            f"{item['balanced_accuracy']:>12.4f}"
            f"{item['f1']:>10.4f}"
        )

    print("\n" + "=" * 60)
    print("RECOMMENDED PROVISIONAL THRESHOLD")
    print("=" * 60)

    for key, value in best.items():

        if isinstance(value, float):

            print(f"{key}: {value:.6f}")

        else:

            print(f"{key}: {value}")


def save_report(results, metrics, best):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    path = (
        REPORT_DIR
        / f"relevance_calibration_{timestamp}.json"
    )

    report = {
        "timestamp": timestamp,
        "reranker_model": RERANKER_MODEL,
        "candidate_k": CANDIDATE_K,
        "top_k": TOP_K,
        "rrf_k": 60,
        "semantic_weight": 0.5,
        "remove_stop_words": False,
        "dataset_size": len(QUESTIONS),
        "results": results,
        "threshold_metrics": metrics,
        "recommended_threshold": best
    }

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False
        )

    print("\nReport saved to:", path)


def main():

    print("=" * 60)
    print("CROSS-ENCODER RELEVANCE CALIBRATION")
    print("=" * 60)

    print("\n[1/5] Loading embedding model...")

    embedding_engine = EmbeddingEngine(
        model_name=MODEL_NAME
    )

    print("\n[2/5] Loading document index...")

    vector_store = load_or_build_index(
        embedding_engine
    )

    print("\n[3/5] Building hybrid retriever...")

    semantic = Retriever(
        embedding_engine,
        vector_store
    )

    keyword = KeywordRetriever(
        vector_store.metadata,
        k1=1.5,
        b=0.75
    )

    hybrid = HybridRetriever(
        semantic_retriever=semantic,
        keyword_retriever=keyword,
        candidate_k=CANDIDATE_K,
        rrf_k=60,
        semantic_weight=0.5,
        remove_stop_words=False
    )

    print("\n[4/5] Loading cross-encoder...")

    reranker = Reranker(
        model_name=RERANKER_MODEL,
        batch_size=4,
        max_length=512,
        device="cpu"
    )

    advanced_retriever = RerankedRetriever(
        retriever=hybrid,
        reranker=reranker,
        candidate_k=CANDIDATE_K
    )

    print("\n[5/5] Collecting relevance scores...")

    results = collect_scores(
        advanced_retriever
    )

    thresholds = build_thresholds(results)

    metrics = [
        evaluate_threshold(results, threshold)
        for threshold in thresholds
    ]

    best = select_threshold(metrics)

    print_summary(metrics, best)

    save_report(results, metrics, best)

    print("\nCALIBRATION COMPLETE!")


if __name__ == "__main__":

    main()
