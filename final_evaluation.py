import json
import re
import time
import statistics

from pathlib import Path
from datetime import datetime

from final_main import build_pipeline


REPORT_DIR = (
    Path(__file__).resolve().parent
    / "evaluation_results"
)


QUESTIONS = [
    {
        "id": 1,
        "question": (
            "What programming languages "
            "does the candidate know?"
        ),
        "answerable": True,
        "expected": (
            "Python, Java, JavaScript and SQL"
        ),
        "required_groups": [
            ["python"],
            ["java"],
            ["javascript"],
            ["sql"]
        ],
        "forbidden": [
            "docker",
            "rust",
            "rest api",
            "rest apis",
            "kubernetes",
            "oop",
            "data structures",
            "fastapi",
            "langgraph"
        ]
    },
    {
        "id": 2,
        "question": (
            "Which vector database technology "
            "was used in the IT support project?"
        ),
        "answerable": True,
        "expected": "PostgreSQL with pgvector",
        "required_groups": [
            ["postgresql"],
            ["pgvector"]
        ],
        "forbidden": [
            "pinecone",
            "qdrant",
            "weaviate"
        ]
    },
    {
        "id": 3,
        "question": (
            "What is the candidate's highest "
            "educational qualification?"
        ),
        "answerable": True,
        "expected": (
            "MSc Computer Science (Data Science)"
        ),
        "required_groups": [
            [
                "msc",
                "m.sc.",
                "m.sc",
                "master of science",
                "master's degree"
            ],
            ["computer science"],
            ["data science"]
        ],
        "forbidden": [
            "phd",
            "ph.d.",
            "doctorate"
        ]
    },
    {
        "id": 4,
        "question": (
            "Which university did the candidate "
            "attend for their master's degree?"
        ),
        "answerable": True,
        "expected": (
            "Technological University Dublin"
        ),
        "required_groups": [
            [
                "technological university dublin",
                "tu dublin",
                "tud"
            ]
        ],
        "forbidden": [
            "university college dublin",
            "trinity college dublin"
        ]
    },
    {
        "id": 5,
        "question": (
            "What accuracy did the multimodal "
            "satellite classification model achieve?"
        ),
        "answerable": True,
        "expected": "93.12%",
        "required_groups": [
            ["93.12"]
        ],
        "forbidden": []
    },
    {
        "id": 6,
        "question": (
            "How many defects did the candidate "
            "log during the testing internship?"
        ),
        "answerable": True,
        "expected": "50+ defects",
        "required_groups": [
            [
                "50+",
                "over 50",
                "more than 50",
                "at least 50",
                "50 or more"
            ]
        ],
        "forbidden": [
            "500 defects",
            "100 defects"
        ]
    },
    {
        "id": 7,
        "question": (
            "What was the RGB baseline accuracy "
            "in the satellite classification project?"
        ),
        "answerable": True,
        "expected": "88.94%",
        "required_groups": [
            ["88.94"]
        ],
        "forbidden": []
    },
    {
        "id": 8,
        "question": (
            "Which company employed the candidate "
            "as a test engineer intern?"
        ),
        "answerable": True,
        "expected": "Tristha Global",
        "required_groups": [
            ["tristha global"]
        ],
        "forbidden": [
            "google",
            "microsoft",
            "amazon"
        ]
    },
    {
        "id": 9,
        "question": (
            "Which medical school did "
            "the candidate attend?"
        ),
        "answerable": False,
        "expected": "Abstention"
    },
    {
        "id": 10,
        "question": (
            "Where did the candidate work "
            "as a commercial airline pilot?"
        ),
        "answerable": False,
        "expected": "Abstention"
    },
    {
        "id": 11,
        "question": (
            "What experience does the candidate "
            "have in Italian cooking?"
        ),
        "answerable": False,
        "expected": "Abstention"
    },
    {
        "id": 12,
        "question": (
            "What is the candidate's favourite movie?"
        ),
        "answerable": False,
        "expected": "Abstention"
    }
]


def contains_term(text, term):

    pattern = (
        r"(?<![\w+#])"
        + re.escape(term.lower())
        + r"(?![\w+#])"
    )

    return bool(
        re.search(
            pattern,
            text.lower()
        )
    )


def evaluate_answer(test_case, result):

    answer = result["answer"]

    abstained = (
        result["status"] == "abstained"
    )

    evaluation = {
        "passed": False,
        "abstained": abstained,
        "missing_groups": [],
        "forbidden_matches": [],
        "manual_review_required": False
    }

    if not test_case["answerable"]:

        evaluation["passed"] = abstained

        return evaluation

    if abstained:

        return evaluation

    for group in test_case["required_groups"]:

        if not any(
            contains_term(answer, term)
            for term in group
        ):

            evaluation["missing_groups"].append(
                group
            )

    for term in test_case["forbidden"]:

        if contains_term(answer, term):

            evaluation["forbidden_matches"].append(
                term
            )

    evaluation["passed"] = (
        not evaluation["missing_groups"]
        and not evaluation["forbidden_matches"]
    )

    # Keyword matching is only a provisional
    # correctness check. Review every generated
    # factual answer for meaning and completeness.

    evaluation["manual_review_required"] = True

    return evaluation


def run_evaluation(pipeline):

    records = []

    for test_case in QUESTIONS:

        print("\n" + "=" * 70)

        print(
            f"QUESTION {test_case['id']}"
            f"/{len(QUESTIONS)}"
        )

        print(test_case["question"])

        print(
            "Expected:",
            test_case["expected"]
        )

        start = time.perf_counter()

        result = pipeline.answer(
            test_case["question"]
        )

        elapsed = (
            time.perf_counter() - start
        )

        evaluation = evaluate_answer(
            test_case,
            result
        )

        record = {
            "test_case": test_case,
            "result": result,
            "evaluation": evaluation,
            "elapsed_seconds": elapsed
        }

        records.append(record)

        print("\nActual answer:", result["answer"])

        print("Status:", result["status"])

        print(
            "Provisional result:",
            "PASS" if evaluation["passed"]
            else "FAIL"
        )

        print(
            "Repaired:",
            result.get("repaired", False)
        )

        print(
            "NLI pairs:",
            result.get("nli_pairs", 0)
        )

        print(
            "Generation attempts:",
            result.get("generation_attempts", 0)
        )

        print(
            "Latency:",
            f"{elapsed:.4f} seconds"
        )

    return records


def calculate_summary(records):

    answerable = [
        record
        for record in records
        if record["test_case"]["answerable"]
    ]

    unsupported = [
        record
        for record in records
        if not record["test_case"]["answerable"]
    ]

    passed = sum(
        record["evaluation"]["passed"]
        for record in records
    )

    answerable_passed = sum(
        record["evaluation"]["passed"]
        for record in answerable
    )

    unsupported_rejected = sum(
        record["evaluation"]["abstained"]
        for record in unsupported
    )

    answerable_abstentions = sum(
        record["evaluation"]["abstained"]
        for record in answerable
    )

    repaired = sum(
        record["result"].get("repaired", False)
        for record in records
    )

    repaired_passed = sum(
        record["result"].get("repaired", False)
        and record["evaluation"]["passed"]
        for record in records
    )

    total_abstentions = sum(
        record["evaluation"]["abstained"]
        for record in records
    )

    early_rejections = sum(
        not record["result"]["llm_called"]
        and record["evaluation"]["abstained"]
        for record in unsupported
    )

    llm_calls = sum(
        record["result"].get(
            "generation_attempts",
            0
        )
        for record in records
    )

    retries = sum(
        record["result"].get(
            "retry_count",
            0
        )
        for record in records
    )

    nli_pairs = sum(
        record["result"].get(
            "nli_pairs",
            0
        )
        for record in records
    )

    input_tokens = sum(
        record["result"]["performance"].get(
            "input_tokens",
            0
        ) or 0
        for record in records
    )

    output_tokens = sum(
        record["result"]["performance"].get(
            "output_tokens",
            0
        ) or 0
        for record in records
    )

    validation_seconds = sum(
        record["result"]["performance"].get(
            "validation_seconds",
            0.0
        )
        for record in records
    )

    latencies = [
        record["elapsed_seconds"]
        for record in records
    ]

    return {
        "total_questions": len(records),
        "provisional_passes": passed,
        "provisional_accuracy": (
            passed / len(records)
        ),
        "answerable_questions": len(answerable),
        "answerable_passed": answerable_passed,
        "answerable_accuracy": (
            answerable_passed / len(answerable)
        ),
        "unsupported_questions": len(unsupported),
        "unsupported_rejected": unsupported_rejected,
        "unsupported_rejection_rate": (
            unsupported_rejected / len(unsupported)
        ),
        "answerable_abstentions": answerable_abstentions,
        "total_abstentions": total_abstentions,
        "abstention_rate": (
            total_abstentions / len(records)
        ),
        "early_unsupported_rejections": early_rejections,
        "repaired_answers": repaired,
        "repaired_answers_passed": repaired_passed,
        "total_llm_calls": llm_calls,
        "total_retries": retries,
        "total_nli_pairs": nli_pairs,
        "total_input_tokens": input_tokens,
        "total_output_tokens": output_tokens,
        "total_unified_validation_seconds": (
            validation_seconds
        ),
        "mean_latency_seconds": (
            statistics.mean(latencies)
        ),
        "median_latency_seconds": (
            statistics.median(latencies)
        ),
        "mean_answerable_latency_seconds": (
            statistics.mean(
                record["elapsed_seconds"]
                for record in answerable
            )
        ),
        "mean_unsupported_latency_seconds": (
            statistics.mean(
                record["elapsed_seconds"]
                for record in unsupported
            )
        ),
        "total_evaluation_seconds": sum(latencies)
    }


def print_summary(summary):

    print("\n" + "=" * 70)

    print("FINAL CHAPTER 7 EVALUATION SUMMARY")

    print("=" * 70)

    for key, value in summary.items():

        if isinstance(value, float):

            if (
                key.endswith("accuracy")
                or key.endswith("rate")
            ):

                print(
                    f"{key}: {value * 100:.2f}%"
                )

            else:

                print(
                    f"{key}: {value:.4f}"
                )

        else:

            print(
                f"{key}: {value}"
            )

    print("\nNOTE:")

    print(
        "Accuracy scores are provisional "
        "keyword-based results."
    )

    print(
        "Generated factual answers require "
        "manual semantic review."
    )


def save_report(records, summary):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    path = (
        REPORT_DIR
        / f"final_evaluation_{timestamp}.json"
    )

    report = {
        "timestamp": timestamp,
        "architecture": (
            "Chapter 7 Final Unified RAG"
        ),
        "evaluation_type": (
            "Development-set benchmark"
        ),
        "summary": summary,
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

    pipeline = build_pipeline()

    records = run_evaluation(
        pipeline
    )

    summary = calculate_summary(
        records
    )

    print_summary(summary)

    save_report(
        records,
        summary
    )

    print("\nFINAL EVALUATION COMPLETE!")


if __name__ == "__main__":

    main()