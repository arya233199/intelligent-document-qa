import json
import time

from pathlib import Path
from datetime import datetime

from advanced_prompt_experiment import build_retriever
from evidence_processor import EvidenceProcessor


REPORT_DIR = (
    Path(__file__).resolve().parent
    / "evaluation_results"
)

TOP_K = 3

CANDIDATE_K = 13

QUESTIONS = [
    "What programming languages does "
    "the candidate know?",

    "Which vector database technology "
    "was used in the IT support project?",

    "What is the candidate's highest "
    "educational qualification?",

    "Which university did the candidate "
    "attend for their master's degree?",

    "What accuracy did the multimodal "
    "satellite classification model achieve?",

    "How many defects did the candidate "
    "log during the testing internship?",

    "What was the RGB baseline accuracy "
    "in the satellite classification project?",

    "Which company employed the candidate "
    "as a test engineer intern?"
]


def display_units(title, units):

    print("\n" + "-" * 70)
    print(title)
    print("-" * 70)

    for unit in units:

        print("\nEvidence ID:", unit["evidence_id"])
        print("Type:", unit["kind"])
        print("Text:", unit["text"])
        print("Heading:", unit["heading"])
        print("Chunk IDs:", unit["chunk_ids"])

        print("Provenance:")

        for source in unit["provenance"]:

            print(
                "  -",
                source["document"],
                "| Page:",
                source["page_number"],
                "| Chunk:",
                source["chunk_id"]
            )


def save_report(records):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    path = (
        REPORT_DIR
        / f"evidence_processing_{timestamp}.json"
    )

    report = {
        "timestamp": timestamp,
        "top_k": TOP_K,
        "candidate_k": CANDIDATE_K,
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
    print("EVIDENCE PROCESSING DEMONSTRATION")
    print("=" * 70)

    print("\nInitialising retriever...")

    retriever = build_retriever()

    processor = EvidenceProcessor(
        window_radius=1,
        max_overlap_words=30,
        min_segment_words=3
    )

    records = []

    for question in QUESTIONS:

        print("\n" + "=" * 70)
        print("QUESTION:", question)
        print("=" * 70)

        retrieval_start = time.perf_counter()

        candidates = retriever.retrieve(
            question,
            top_k=CANDIDATE_K
        )

        retrieval_seconds = (
            time.perf_counter()
            - retrieval_start
        )

        selected = candidates[:TOP_K]

        processing_start = time.perf_counter()

        result = processor.process(
            selected_chunks=selected,
            all_chunks=candidates
        )

        processing_seconds = (
            time.perf_counter()
            - processing_start
        )

        display_units(
            "CLEAN CHUNKS",
            result["chunks"]
        )

        display_units(
            "EVIDENCE SEGMENTS",
            result["segments"]
        )

        display_units(
            "ADJACENT EVIDENCE WINDOWS",
            result["windows"]
        )

        print("\nSTATISTICS")

        for key, value in result[
            "statistics"
        ].items():

            print(f"{key}: {value}")

        print(
            "Retrieval seconds:",
            f"{retrieval_seconds:.6f}"
        )

        print(
            "Processing seconds:",
            f"{processing_seconds:.6f}"
        )

        records.append({
            "question": question,
            "retrieval_seconds": retrieval_seconds,
            "processing_seconds": processing_seconds,
            **result
        })

    print("\n" + "=" * 70)
    print("FINAL PROCESSING SUMMARY")
    print("=" * 70)

    total_before = sum(
        record["statistics"][
            "total_before_deduplication"
        ]
        for record in records
    )

    total_after = sum(
        record["statistics"][
            "total_after_deduplication"
        ]
        for record in records
    )

    total_removed = total_before - total_after

    reduction = (
        total_removed / total_before * 100
        if total_before else 0
    )

    mean_processing = sum(
        record["processing_seconds"]
        for record in records
    ) / len(records)

    contextualised_count = sum(
        1
        for record in records
        for unit in record["segments"]
        if unit["kind"]
        == "contextualised_segment"
    )

    print("Questions processed:", len(records))

    print(
        "Total evidence before deduplication:",
        total_before
    )

    print(
        "Total unique evidence:",
        total_after
    )

    print(
        "Duplicate evidence removed:",
        total_removed
    )

    print(
        "Deduplication reduction:",
        f"{reduction:.2f}%"
    )

    print(
        "Contextualised segments:",
        contextualised_count
    )

    print(
        "Mean processing latency:",
        f"{mean_processing * 1000:.4f} ms"
    )

    save_report(records)

    print("\nEVIDENCE PROCESSING COMPLETE!")


if __name__ == "__main__":

    main()