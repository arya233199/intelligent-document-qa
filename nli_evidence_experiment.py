import gc
import json
import re
import time

from pathlib import Path
from datetime import datetime

from advanced_prompt_experiment import build_retriever
from context_builder import ContextBuilder
from nli_engine import NLIEngine


REPORT_DIR = (
    Path(__file__).resolve().parent
    / "evaluation_results"
)

TOP_K = 3
CANDIDATE_K = 13
ENTAILMENT_THRESHOLD = 0.80
MAX_CONTEXT_CHARS = 4000

STRATEGIES = [
    "A_raw_context",
    "B_clean_context",
    "C_individual_chunks",
    "D_individual_sentences",
    "E_adjacent_windows"
]

EXPERIMENTS = [
    {
        "id": 1,
        "question": (
            "What programming languages does "
            "the candidate know?"
        ),
        "supported": (
            "The candidate knows Python, Java, "
            "JavaScript and SQL."
        ),
        "unsupported": (
            "The candidate knows Python, Java, "
            "JavaScript, SQL and Rust."
        )
    },
    {
        "id": 2,
        "question": (
            "Which vector database technology "
            "was used in the IT support project?"
        ),
        "supported": (
            "The IT support project used "
            "PostgreSQL with pgvector."
        ),
        "unsupported": (
            "The IT support project used "
            "Pinecone as its vector database."
        )
    },
    {
        "id": 3,
        "question": (
            "What is the candidate's highest "
            "educational qualification?"
        ),
        "supported": (
            "The candidate holds an MSc in "
            "Computer Science (Data Science)."
        ),
        "unsupported": (
            "The candidate holds a PhD "
            "in Computer Science."
        )
    },
    {
        "id": 4,
        "question": (
            "Which university did the candidate "
            "attend for their master's degree?"
        ),
        "supported": (
            "The candidate attended "
            "Technological University Dublin "
            "for their master's degree."
        ),
        "unsupported": (
            "The candidate attended "
            "University College Dublin "
            "for their master's degree."
        )
    },
    {
        "id": 5,
        "question": (
            "What accuracy did the multimodal "
            "satellite classification model achieve?"
        ),
        "supported": (
            "The multimodal satellite classification "
            "model achieved 93.12% accuracy."
        ),
        "unsupported": (
            "The multimodal satellite classification "
            "model achieved 98.12% accuracy."
        )
    },
    {
        "id": 6,
        "question": (
            "How many defects did the candidate "
            "log during the testing internship?"
        ),
        "supported": (
            "The candidate logged 50+ defects."
        ),
        "unsupported": (
            "The candidate logged 500 defects."
        )
    },
    {
        "id": 7,
        "question": (
            "What was the RGB baseline accuracy "
            "in the satellite classification project?"
        ),
        "supported": (
            "The RGB baseline achieved "
            "88.94% accuracy."
        ),
        "unsupported": (
            "The RGB baseline achieved "
            "93.12% accuracy."
        )
    },
    {
        "id": 8,
        "question": (
            "Which company employed the candidate "
            "as a test engineer intern?"
        ),
        "supported": (
            "The candidate worked as a test "
            "engineer intern at Tristha Global."
        ),
        "unsupported": (
            "The candidate worked as a test "
            "engineer intern at Google."
        )
    }
]


def clean_text(text):
    return re.sub(
        r"\s+",
        " ",
        text
    ).strip()


def split_sentences(text):
    # Split on sentence endings without splitting
    # decimal numbers such as 93.12.

    segments = re.split(
        r"(?<=[.!?])\s+|[\r\n]+|[•▪]",
        text
    )

    cleaned = [
        clean_text(segment)
        for segment in segments
    ]

    return [
        segment
        for segment in cleaned
        if len(segment.split()) >= 3
    ]


def get_chunk_position(chunk_id):
    match = re.search(
        r"_p(\d+)_c(\d+)$",
        chunk_id
    )

    if match is None:
        return None

    return (
        int(match.group(1)),
        int(match.group(2))
    )


def merge_overlapping_text(left, right):
    left_words = left.split()
    right_words = right.split()

    max_overlap = min(
        len(left_words),
        len(right_words),
        30
    )

    for size in range(max_overlap, 0, -1):
        left_end = left_words[-size:]
        right_start = right_words[:size]

        if left_end == right_start:
            return " ".join(
                left_words + right_words[size:]
            )

    return left + " " + right


def build_adjacent_windows(
    selected_chunks,
    all_chunks
):
    windows = []

    for selected in selected_chunks:
        position = get_chunk_position(
            selected["chunk_id"]
        )

        if position is None:
            continue

        page, index = position

        neighbours = []

        for chunk in all_chunks:
            if chunk["source"] != selected["source"]:
                continue

            other_position = get_chunk_position(
                chunk["chunk_id"]
            )

            if other_position is None:
                continue

            other_page, other_index = other_position

            if (
                other_page == page
                and abs(other_index - index) <= 1
            ):
                neighbours.append(
                    (other_index, chunk)
                )

        neighbours.sort(
            key=lambda item: item[0]
        )

        merged = ""

        chunk_ids = []

        for _, chunk in neighbours:
            text = clean_text(chunk["text"])

            if not merged:
                merged = text
            else:
                merged = merge_overlapping_text(
                    merged,
                    text
                )

            chunk_ids.append(
                chunk["chunk_id"]
            )

        if merged:
            windows.append({
                "id": "window_" + selected["chunk_id"],
                "text": merged,
                "chunk_ids": chunk_ids
            })

    return windows


def deduplicate_evidence(evidence):
    unique = []
    seen = set()

    for item in evidence:
        text = item["text"].strip()

        if not text or text in seen:
            continue

        seen.add(text)
        unique.append(item)

    return unique


def prepare_evidence(retriever):
    builder = ContextBuilder(
        max_context_chars=MAX_CONTEXT_CHARS
    )

    prepared = []

    for experiment in EXPERIMENTS:
        question = experiment["question"]

        print("\nPreparing:", question)

        candidates = retriever.retrieve(
            question,
            top_k=CANDIDATE_K
        )

        selected = candidates[:TOP_K]

        context_result = builder.build(
            selected
        )

        used_ids = {
            source["chunk_id"]
            for source in context_result["sources"]
        }

        selected = [
            chunk
            for chunk in selected
            if chunk["chunk_id"] in used_ids
        ]

        if not selected:
            raise RuntimeError(
                "No usable evidence for: " + question
            )

        individual_chunks = [
            {
                "id": chunk["chunk_id"],
                "text": clean_text(chunk["text"]),
                "chunk_ids": [chunk["chunk_id"]]
            }
            for chunk in selected
        ]

        sentences = []

        for chunk in selected:
            for index, sentence in enumerate(
                split_sentences(chunk["text"]),
                start=1
            ):
                sentences.append({
                    "id": (
                        chunk["chunk_id"]
                        + f"_sentence_{index}"
                    ),
                    "text": sentence,
                    "chunk_ids": [chunk["chunk_id"]]
                })

        selected_ids = [
            chunk["chunk_id"]
            for chunk in selected
        ]

        strategies = {
            "A_raw_context": [
                {
                    "id": "raw_context",
                    "text": context_result["context"],
                    "chunk_ids": selected_ids
                }
            ],

            "B_clean_context": [
                {
                    "id": "clean_context",
                    "text": "\n".join(
                        chunk["text"]
                        for chunk in individual_chunks
                    ),
                    "chunk_ids": selected_ids
                }
            ],

            "C_individual_chunks": individual_chunks,

            "D_individual_sentences": sentences,

            "E_adjacent_windows": (
                build_adjacent_windows(
                    selected,
                    candidates
                )
            )
        }

        strategies = {
            name: deduplicate_evidence(items)
            for name, items in strategies.items()
        }

        prepared.append({
            **experiment,
            "strategies": strategies
        })

        print("Selected chunks:", selected_ids)

        for name, items in strategies.items():
            print(
                f"  {name}: "
                f"{len(items)} evidence units"
            )

    return prepared


def evaluate_strategy(
    engine,
    evidence_units,
    hypothesis
):
    if not evidence_units:
        return {
            "valid": False,
            "best_entailment": 0.0,
            "best_evidence": None,
            "max_contradiction": 0.0,
            "predictions": [],
            "latency_seconds": 0.0,
            "pairs_evaluated": 0
        }

    pairs = [
        (item["text"], hypothesis)
        for item in evidence_units
    ]

    start = time.perf_counter()

    predictions = engine.predict_batch(
        pairs
    )

    latency = (
        time.perf_counter() - start
    )

    detailed = []

    for evidence, prediction in zip(
        evidence_units,
        predictions
    ):
        detailed.append({
            "evidence_id": evidence["id"],
            "chunk_ids": evidence["chunk_ids"],
            **prediction
        })

    best = max(
        detailed,
        key=lambda item: item["entailment"]
    )

    max_contradiction = max(
        item["contradiction"]
        for item in detailed
    )

    valid = (
        best["label"] == "entailment"
        and best["entailment"]
        >= ENTAILMENT_THRESHOLD
    )

    return {
        "valid": valid,
        "best_entailment": best["entailment"],
        "best_evidence": best,
        "max_contradiction": max_contradiction,
        "predictions": detailed,
        "latency_seconds": latency,
        "pairs_evaluated": len(pairs)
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
        "f1": f1,
        "mean_latency_seconds": (
            sum(
                item["latency_seconds"]
                for item in records
            ) / len(records)
        ),
        "total_pairs": sum(
            item["pairs_evaluated"]
            for item in records
        )
    }


def run_experiment(engine, prepared):
    records = []

    for experiment in prepared:
        print("\n" + "=" * 70)
        print("QUESTION:", experiment["question"])
        print("=" * 70)

        for label in ["supported", "unsupported"]:
            hypothesis = experiment[label]

            expected_valid = (
                label == "supported"
            )

            print("\nHypothesis:", hypothesis)
            print("Expected valid:", expected_valid)

            for strategy in STRATEGIES:
                evidence_units = experiment[
                    "strategies"
                ][strategy]

                result = evaluate_strategy(
                    engine,
                    evidence_units,
                    hypothesis
                )

                record = {
                    "question_id": experiment["id"],
                    "question": experiment["question"],
                    "hypothesis": hypothesis,
                    "strategy": strategy,
                    "expected_valid": expected_valid,
                    **result
                }

                record["correct"] = (
                    record["valid"]
                    == expected_valid
                )

                records.append(record)

                print("\nStrategy:", strategy)

                print(
                    "Best entailment:",
                    f"{result['best_entailment']:.4%}"
                )

                print(
                    "Max contradiction:",
                    f"{result['max_contradiction']:.4%}"
                )

                print("Accepted:", result["valid"])
                print("Correct:", record["correct"])

                print(
                    "Pairs evaluated:",
                    result["pairs_evaluated"]
                )

                print(
                    "Latency:",
                    f"{result['latency_seconds']:.4f}s"
                )

                best = result["best_evidence"]

                if best is not None:
                    print(
                        "Best evidence ID:",
                        best["evidence_id"]
                    )

                    print(
                        "Best evidence text:",
                        best["premise"]
                    )

                print("-" * 50)

    return records


def print_summary(records):
    summaries = {}

    print("\n" + "=" * 70)
    print("FINAL STRATEGY COMPARISON")
    print("=" * 70)

    for strategy in STRATEGIES:
        selected = [
            record
            for record in records
            if record["strategy"] == strategy
        ]

        metrics = calculate_metrics(
            selected
        )

        summaries[strategy] = metrics

        print("\nStrategy:", strategy)

        for name, value in metrics.items():
            if isinstance(value, float):
                print(f"{name}: {value:.4f}")
            else:
                print(f"{name}: {value}")

    print("\n" + "=" * 70)
    print("SUPPORTED HYPOTHESIS SCORES")
    print("=" * 70)

    for experiment in EXPERIMENTS:
        print(
            "\nQuestion:",
            experiment["question"]
        )

        selected = [
            record
            for record in records
            if (
                record["question_id"]
                == experiment["id"]
                and record["expected_valid"]
            )
        ]

        for record in selected:
            print(
                record["strategy"],
                f"{record['best_entailment']:.4%}"
            )

    return summaries


def save_report(
    prepared,
    records,
    summaries,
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
        / f"nli_evidence_experiment_{timestamp}.json"
    )

    report = {
        "timestamp": timestamp,
        "model": NLIEngine.MODEL_NAME,
        "entailment_threshold": (
            ENTAILMENT_THRESHOLD
        ),
        "total_seconds": total_seconds,
        "summaries": summaries,
        "prepared_evidence": prepared,
        "records": records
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
    print("NLI EVIDENCE ISOLATION EXPERIMENT")
    print("=" * 70)

    print("\nInitialising retriever...")

    retriever = build_retriever()

    prepared = prepare_evidence(
        retriever
    )

    # Release retrieval models before NLI
    # inference to reduce memory consumption.

    del retriever
    gc.collect()

    print("\nInitialising NLI model...")

    engine = NLIEngine(
        batch_size=4,
        max_length=512,
        device="cpu"
    )

    start = time.perf_counter()

    records = run_experiment(
        engine,
        prepared
    )

    total_seconds = (
        time.perf_counter() - start
    )

    summaries = print_summary(
        records
    )

    print(
        "\nTotal strategy evaluations:",
        len(records)
    )

    print(
        "Total experiment time:",
        f"{total_seconds:.4f}s"
    )

    save_report(
        prepared,
        records,
        summaries,
        total_seconds
    )

    print("\nEVIDENCE EXPERIMENT COMPLETE!")


if __name__ == "__main__":
    main()