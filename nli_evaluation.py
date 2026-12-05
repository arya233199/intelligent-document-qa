
import json
import time

from pathlib import Path
from datetime import datetime

from nli_engine import NLIEngine

from semantic_similarity_demo import EXPERIMENTS


BASE_DIR = Path(__file__).resolve().parent

REPORT_DIR = BASE_DIR / "evaluation_results"


EXPECTED_LABELS = {

    "SUPPORTED": "entailment",

    "CONTRADICTED": "contradiction",

    "UNSUPPORTED": "neutral",

    "PARTIALLY UNSUPPORTED": "neutral",

    "CATEGORY ERROR": "contradiction",

    "SUPPORTED BUT INCOMPLETE": "entailment"

}


def evaluate(engine):

    results = []

    for experiment in EXPERIMENTS:

        print("\n" + "=" * 70)

        print(
            "EXPERIMENT:",
            experiment["name"]
        )

        print("=" * 70)

        evidence = experiment["evidence"]

        answers = experiment["answers"]

        pairs = [
            (evidence, item["text"])
            for item in answers
        ]

        predictions = engine.predict_batch(
            pairs
        )

        for item, prediction in zip(
            answers,
            predictions
        ):

            expected = EXPECTED_LABELS[
                item["label"]
            ]

            correct = (
                prediction["label"] == expected
            )

            result = {
                "experiment": experiment["name"],
                "original_label": item["label"],
                "expected_nli_label": expected,
                "classification_correct": correct,
                **prediction
            }

            results.append(result)

            print("\nEvidence:", evidence)

            print("Answer:", item["text"])

            print(
                "Original label:",
                item["label"]
            )

            print("Expected NLI:", expected)

            print(
                "Predicted NLI:",
                prediction["label"]
            )

            print(
                "Entailment:",
                f"{prediction['entailment']:.4%}"
            )

            print(
                "Neutral:",
                f"{prediction['neutral']:.4%}"
            )

            print(
                "Contradiction:",
                f"{prediction['contradiction']:.4%}"
            )

            print(
                "Classification correct:",
                correct
            )

            print("-" * 70)

        print(
            "Batch inference time:",
            f"{predictions[0]['batch_latency_seconds']:.4f}s"
        )

    return results


def safe_divide(a, b):

    return a / b if b else 0.0


def evaluate_threshold(results, threshold):

    tp = tn = fp = fn = 0

    for result in results:

        # Strict answer acceptance:
        # incomplete answers are unacceptable.

        actual = (
            result["original_label"]
            == "SUPPORTED"
        )

        predicted = (
            result["label"] == "entailment"
            and result["entailment"] >= threshold
        )

        if actual and predicted:
            tp += 1

        elif not actual and not predicted:
            tn += 1

        elif not actual and predicted:
            fp += 1

        else:
            fn += 1

    precision = safe_divide(
        tp,
        tp + fp
    )

    recall = safe_divide(
        tp,
        tp + fn
    )

    specificity = safe_divide(
        tn,
        tn + fp
    )

    accuracy = safe_divide(
        tp + tn,
        len(results)
    )

    f1 = safe_divide(
        2 * precision * recall,
        precision + recall
    )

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
        "balanced_accuracy": (
            recall + specificity
        ) / 2,
        "f1": f1
    }


def print_confusion_matrix(results):

    labels = [
        "entailment",
        "neutral",
        "contradiction"
    ]

    print("\n" + "=" * 70)

    print("NLI CONFUSION MATRIX")

    print("=" * 70)

    print(
        f"{'Actual / Predicted':>22}",
        end=""
    )

    for label in labels:

        print(f"{label:>16}", end="")

    print()

    for actual in labels:

        print(f"{actual:>22}", end="")

        for predicted in labels:

            count = sum(
                result["expected_nli_label"] == actual
                and result["label"] == predicted
                for result in results
            )

            print(f"{count:>16}", end="")

        print()


def print_threshold_summary(metrics):

    print("\n" + "=" * 90)

    print("STRICT ANSWER ACCEPTANCE ANALYSIS")

    print("=" * 90)

    print(
        f"{'Threshold':>12}"
        f"{'TP':>5}"
        f"{'TN':>5}"
        f"{'FP':>5}"
        f"{'FN':>5}"
        f"{'Accuracy':>12}"
        f"{'Balanced':>12}"
        f"{'F1':>12}"
    )

    for item in metrics:

        print(
            f"{item['threshold']:>12.2f}"
            f"{item['tp']:>5}"
            f"{item['tn']:>5}"
            f"{item['fp']:>5}"
            f"{item['fn']:>5}"
            f"{item['accuracy']:>12.4f}"
            f"{item['balanced_accuracy']:>12.4f}"
            f"{item['f1']:>12.4f}"
        )


def save_report(
    results,
    metrics,
    classification_accuracy,
    total_seconds
):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    path = (
        REPORT_DIR
        / f"nli_evaluation_{timestamp}.json"
    )

    report = {
        "timestamp": timestamp,
        "model": NLIEngine.MODEL_NAME,
        "dataset_size": len(results),
        "nli_classification_accuracy": (
            classification_accuracy
        ),
        "total_evaluation_seconds": total_seconds,
        "results": results,
        "threshold_metrics": metrics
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
            ensure_ascii=False,
            allow_nan=False
        )

    print("\nReport saved to:", path)


def main():

    print("=" * 70)

    print("NLI FACTUAL VERIFICATION BENCHMARK")

    print("=" * 70)

    engine = NLIEngine()

    start = time.perf_counter()

    results = evaluate(engine)

    total_seconds = (
        time.perf_counter() - start
    )

    correct = sum(
        result["classification_correct"]
        for result in results
    )

    classification_accuracy = (
        correct / len(results)
    )

    print_confusion_matrix(results)

    print(
        "\nCorrect NLI classifications:",
        f"{correct}/{len(results)}"
    )

    print(
        "NLI classification accuracy:",
        f"{classification_accuracy:.2%}"
    )

    thresholds = [
        0.50,
        0.60,
        0.70,
        0.80,
        0.90,
        0.95
    ]

    metrics = [
        evaluate_threshold(
            results,
            threshold
        )
        for threshold in thresholds
    ]

    print_threshold_summary(metrics)

    print(
        "\nTotal evaluation time:",
        f"{total_seconds:.4f}s"
    )

    save_report(
        results,
        metrics,
        classification_accuracy,
        total_seconds
    )

    print("\nNLI EVALUATION COMPLETE!")


if __name__ == "__main__":

    main()
