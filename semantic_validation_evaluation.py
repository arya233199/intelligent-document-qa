import json
import time

from pathlib import Path
from datetime import datetime

from nli_engine import NLIEngine
from semantic_validator import SemanticValidator
from semantic_similarity_demo import EXPERIMENTS


REPORT_DIR = (
    Path(__file__).resolve().parent
    / "evaluation_results"
)

QUESTIONS = {
    "Numerical Accuracy": (
        "What accuracy did the multimodal CNN achieve?"
    ),

    "Educational Qualification": (
        "What qualification does the candidate hold?"
    ),

    "Programming Languages": (
        "Which programming languages "
        "does the candidate know?"
    ),

    "Negation": (
        "What programming experience "
        "does the candidate have?"
    )
}


def calculate_metrics(records):
    tp = tn = fp = fn = 0

    for record in records:
        actual = record["expected_valid"]
        predicted = record["valid"]

        if actual and predicted:
            tp += 1

        elif not actual and not predicted:
            tn += 1

        elif not actual and predicted:
            fp += 1

        else:
            fn += 1

    precision = (
        tp / (tp + fp)
        if tp + fp else 0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn else 0
    )

    specificity = (
        tn / (tn + fp)
        if tn + fp else 0
    )

    f1 = (
        2 * precision * recall
        / (precision + recall)
        if precision + recall else 0
    )

    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": (tp + tn) / len(records),
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "balanced_accuracy": (
            recall + specificity
        ) / 2,
        "f1": f1
    }


def main():
    print("=" * 70)
    print("COMBINED SEMANTIC VALIDATION BENCHMARK")
    print("=" * 70)

    engine = NLIEngine()

    validator = SemanticValidator(
        nli_engine=engine,
        entailment_threshold=0.80
    )

    records = []

    benchmark_start = time.perf_counter()

    for experiment in EXPERIMENTS:
        print("\n" + "=" * 70)
        print("EXPERIMENT:", experiment["name"])
        print("=" * 70)

        question = QUESTIONS[experiment["name"]]
        evidence = experiment["evidence"]

        for item in experiment["answers"]:
            start = time.perf_counter()

            result = validator.validate(
                question=question,
                answer=item["text"],
                evidence=evidence
            )

            latency = time.perf_counter() - start

            expected_valid = (
                item["label"] == "SUPPORTED"
            )

            correct = (
                result["valid"] == expected_valid
            )

            record = {
                **result,
                "experiment": experiment["name"],
                "evidence": evidence,
                "original_label": item["label"],
                "expected_valid": expected_valid,
                "correct": correct,
                "latency_seconds": latency
            }

            records.append(record)

            print("\nQuestion:", question)
            print("Answer:", item["text"])
            print("Ground truth:", item["label"])
            print("Expected valid:", expected_valid)
            print("Actual valid:", result["valid"])
            print("Status:", result["status"])
            print("NLI called:", result["nli_called"])

            if result["nli"] is not None:
                print(
                    "Entailment:",
                    f"{result['nli']['entailment']:.4%}"
                )

            if result["issues"]:
                print("Issues:")

                for issue in result["issues"]:
                    print(" -", issue)

            print("Correct decision:", correct)
            print("Latency:", f"{latency:.4f}s")
            print("-" * 70)

    total_seconds = (
        time.perf_counter() - benchmark_start
    )

    metrics = calculate_metrics(records)

    nli_calls = sum(
        record["nli_called"]
        for record in records
    )

    rule_rejections = sum(
        record["status"] == "rule_validation_failed"
        for record in records
    )

    print("\n" + "=" * 70)
    print("FINAL VALIDATION RESULTS")
    print("=" * 70)

    for name, value in metrics.items():
        if isinstance(value, float):
            print(f"{name}: {value:.4f}")
        else:
            print(f"{name}: {value}")

    print("\nTotal answers:", len(records))
    print("NLI calls:", nli_calls)
    print("Rule-based rejections:", rule_rejections)
    print("NLI calls avoided:", len(records) - nli_calls)

    print(
        "Total benchmark time:",
        f"{total_seconds:.4f}s"
    )

    print(
        "Mean validation latency:",
        f"{total_seconds / len(records):.4f}s"
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    path = (
        REPORT_DIR
        / f"semantic_validation_{timestamp}.json"
    )

    report = {
        "timestamp": timestamp,
        "entailment_threshold": 0.80,
        "metrics": metrics,
        "nli_calls": nli_calls,
        "rule_rejections": rule_rejections,
        "total_seconds": total_seconds,
        "records": records
    }

    with open(path, "w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        )

    print("\nReport saved to:", path)
    print("\nSEMANTIC VALIDATION COMPLETE!")


if __name__ == "__main__":
    main()