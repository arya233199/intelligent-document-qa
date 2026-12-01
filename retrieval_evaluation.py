
import json
import statistics

from datetime import datetime, timezone

from main import (
    BASE_DIR,
    MODEL_NAME,
    CHUNK_SIZE,
    OVERLAP,
    load_or_build_index
)

from embeddings import EmbeddingEngine
from retriever import Retriever


# ==========================================
# CONFIGURATION
# ==========================================

DATASET_PATH = BASE_DIR / "evaluation_dataset.json"

REPORT_DIR = BASE_DIR / "evaluation_results"

K_VALUES = [1, 3, 5, 10]

THRESHOLDS = [
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
    0.35,
    0.40
]


# ==========================================
# LOAD EVALUATION DATASET
# ==========================================

def load_dataset():

    with open(
        DATASET_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        dataset = json.load(file)

    if not dataset:

        raise ValueError(
            "Evaluation dataset is empty."
        )

    return dataset


# ==========================================
# RETRIEVAL METRICS
# ==========================================

def precision_at_k(retrieved_ids, relevant_ids, k):

    retrieved = retrieved_ids[:k]

    relevant = set(relevant_ids)

    hits = len(
        set(retrieved).intersection(relevant)
    )

    return hits / k


def recall_at_k(retrieved_ids, relevant_ids, k):

    relevant = set(relevant_ids)

    if not relevant:

        return 0.0

    retrieved = retrieved_ids[:k]

    hits = len(
        set(retrieved).intersection(relevant)
    )

    return hits / len(relevant)


def reciprocal_rank(retrieved_ids, relevant_ids, k):

    relevant = set(relevant_ids)

    for rank, chunk_id in enumerate(
        retrieved_ids[:k],
        start=1
    ):

        if chunk_id in relevant:

            return 1 / rank

    return 0.0


def hit_rate_at_k(retrieved_ids, relevant_ids, k):

    retrieved = set(retrieved_ids[:k])

    relevant = set(relevant_ids)

    return int(
        bool(retrieved.intersection(relevant))
    )


# ==========================================
# RETRIEVE ALL EVALUATION QUESTIONS
# ==========================================

def collect_results(retriever, dataset):

    collected = []

    for item in dataset:

        results = retriever.retrieve(
            item["question"],
            top_k=max(K_VALUES)
        )

        retrieved_ids = [
            result["chunk_id"]
            for result in results
        ]

        top_similarity = None

        if results:

            top_similarity = float(
                results[0]["similarity"]
            )

        collected.append({
            "id": item["id"],
            "question": item["question"],
            "answerable": item["answerable"],
            "relevant_chunks": item["relevant_chunks"],
            "retrieved_chunks": retrieved_ids,
            "top_similarity": top_similarity
        })

        print("\nQuestion:", item["question"])

        print(
            "Expected relevant chunks:",
            item["relevant_chunks"]
        )

        print(
            "Top retrieved chunk:",
            retrieved_ids[0] if retrieved_ids else None
        )

        print(
            "Top similarity:",
            top_similarity
        )

    return collected


# ==========================================
# EVALUATE RETRIEVAL QUALITY
# ==========================================

def evaluate_retrieval(collected):

    answerable = [
        item
        for item in collected
        if item["answerable"]
    ]

    if not answerable:

        raise ValueError(
            "No answerable evaluation questions."
        )

    evaluation = {}

    for k in K_VALUES:

        precision_scores = []

        recall_scores = []

        reciprocal_ranks = []

        hit_scores = []

        for item in answerable:

            retrieved = item["retrieved_chunks"]

            relevant = item["relevant_chunks"]

            precision_scores.append(
                precision_at_k(retrieved, relevant, k)
            )

            recall_scores.append(
                recall_at_k(retrieved, relevant, k)
            )

            reciprocal_ranks.append(
                reciprocal_rank(retrieved, relevant, k)
            )

            hit_scores.append(
                hit_rate_at_k(retrieved, relevant, k)
            )

        metrics = {
            "precision": statistics.mean(
                precision_scores
            ),
            "recall": statistics.mean(
                recall_scores
            ),
            "mrr": statistics.mean(
                reciprocal_ranks
            ),
            "hit_rate": statistics.mean(
                hit_scores
            )
        }

        evaluation[f"top_{k}"] = metrics

        print("\n" + "=" * 50)

        print(f"RETRIEVAL METRICS @ K={k}")

        print("=" * 50)

        print(
            f"Precision@{k}: "
            f"{metrics['precision']:.4f}"
        )

        print(
            f"Recall@{k}: "
            f"{metrics['recall']:.4f}"
        )

        print(
            f"MRR@{k}: "
            f"{metrics['mrr']:.4f}"
        )

        print(
            f"Hit Rate@{k}: "
            f"{metrics['hit_rate']:.4f}"
        )

    return evaluation


# ==========================================
# EVALUATE SIMILARITY THRESHOLDS
# ==========================================

def evaluate_thresholds(collected):

    threshold_results = []

    for threshold in THRESHOLDS:

        tp = 0

        tn = 0

        fp = 0

        fn = 0

        for item in collected:

            similarity = item["top_similarity"]

            predicted_answerable = (
                similarity is not None
                and similarity >= threshold
            )

            actual_answerable = item["answerable"]

            if predicted_answerable and actual_answerable:

                tp += 1

            elif predicted_answerable and not actual_answerable:

                fp += 1

            elif not predicted_answerable and actual_answerable:

                fn += 1

            else:

                tn += 1

        accuracy = (
            (tp + tn) / len(collected)
        )

        precision = (
            tp / (tp + fp)
            if tp + fp > 0
            else 0.0
        )

        recall = (
            tp / (tp + fn)
            if tp + fn > 0
            else 0.0
        )

        f1 = (
            2 * precision * recall
            / (precision + recall)
            if precision + recall > 0
            else 0.0
        )

        threshold_results.append({
            "threshold": threshold,
            "true_positives": tp,
            "true_negatives": tn,
            "false_positives": fp,
            "false_negatives": fn,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1
        })

        print("\nThreshold:", threshold)

        print("TP:", tp, "| TN:", tn)

        print("FP:", fp, "| FN:", fn)

        print(f"Accuracy: {accuracy:.4f}")

        print(f"F1 score: {f1:.4f}")

    return threshold_results


# ==========================================
# SAVE EVALUATION REPORT
# ==========================================

def save_report(report):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S_%f")

    report_path = (
        REPORT_DIR
        / f"evaluation_{timestamp}.json"
    )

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

    print("\nEvaluation report saved:")

    print(report_path)


# ==========================================
# MAIN APPLICATION
# ==========================================

def main():

    print("=" * 60)

    print("RAG RETRIEVAL QUALITY EVALUATION")

    print("=" * 60)

    if CHUNK_SIZE != 50 or OVERLAP != 10:

        raise ValueError(
            "Restore chunk size 50 and overlap 10 "
            "before using this evaluation dataset."
        )

    dataset = load_dataset()

    print("\nTotal questions:", len(dataset))

    print(
        "Answerable:",
        sum(item["answerable"] for item in dataset)
    )

    print(
        "Unanswerable:",
        sum(not item["answerable"] for item in dataset)
    )

    embedding_engine = EmbeddingEngine(
        model_name=MODEL_NAME
    )

    vector_store = load_or_build_index(
        embedding_engine
    )

    retriever = Retriever(
        embedding_engine,
        vector_store
    )

    collected = collect_results(
        retriever,
        dataset
    )

    retrieval_metrics = evaluate_retrieval(
        collected
    )

    print("\n" + "=" * 60)

    print("SIMILARITY THRESHOLD EVALUATION")

    print("=" * 60)

    threshold_metrics = evaluate_thresholds(
        collected
    )

    best_threshold = max(
        threshold_metrics,
        key=lambda item: (
            item["f1"],
            item["recall"]
        )
    )

    print("\nBest observed threshold:")

    print(best_threshold["threshold"])

    print(
        f"F1 score: "
        f"{best_threshold['f1']:.4f}"
    )

    print(
        "Note: This threshold requires "
        "independent validation."
    )

    report = {
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "configuration": {
            "model": MODEL_NAME,
            "chunk_size": CHUNK_SIZE,
            "overlap": OVERLAP,
            "k_values": K_VALUES
        },
        "retrieval_metrics": retrieval_metrics,
        "threshold_metrics": threshold_metrics,
        "best_observed_threshold": best_threshold,
        "question_results": collected
    }

    save_report(report)

    print("\nEvaluation completed successfully!")


if __name__ == "__main__":

    main()
