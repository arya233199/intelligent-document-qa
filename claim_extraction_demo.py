import json
import time

from pathlib import Path
from datetime import datetime

from claim_extractor import ClaimExtractor


REPORT_DIR = (
    Path(__file__).resolve().parent
    / "evaluation_results"
)


EXPERIMENTS = [
    {
        "name": "Correct programming languages",
        "question": (
            "What programming languages "
            "does the candidate know?"
        ),
        "answer": (
            "The candidate knows Python, "
            "Java, JavaScript and SQL."
        ),
        "expected_claims": 4
    },
    {
        "name": "Unsupported entity",
        "question": (
            "What programming languages "
            "does the candidate know?"
        ),
        "answer": (
            "The candidate knows Python, "
            "Java, SQL and Rust."
        ),
        "expected_claims": 4
    },
    {
        "name": "Category mismatch",
        "question": (
            "What programming languages "
            "does the candidate know?"
        ),
        "answer": (
            "The candidate knows Python, Java, "
            "JavaScript, SQL, REST APIs and Docker."
        ),
        "expected_claims": 6
    },
    {
        "name": "Database technology",
        "question": (
            "Which vector database technology "
            "was used in the IT support project?"
        ),
        "answer": (
            "The IT support project used "
            "PostgreSQL with pgvector."
        ),
        "expected_claims": 1
    },
    {
        "name": "Educational qualification",
        "question": (
            "What is the candidate's highest "
            "educational qualification?"
        ),
        "answer": (
            "The candidate holds an M.Sc. "
            "in Computer Science (Data Science)."
        ),
        "expected_claims": 1
    },
    {
        "name": "University",
        "question": (
            "Which university did the candidate "
            "attend for their master's degree?"
        ),
        "answer": (
            "The candidate attended "
            "Technological University Dublin."
        ),
        "expected_claims": 1
    },
    {
        "name": "Numerical comparison",
        "question": (
            "What accuracy did the satellite "
            "classification model achieve?"
        ),
        "answer": (
            "The multimodal CNN achieved 93.12% "
            "versus an 88.94% RGB baseline."
        ),
        "expected_claims": 1
    },
    {
        "name": "Defect count",
        "question": (
            "How many defects did the "
            "candidate log?"
        ),
        "answer": (
            "The candidate logged 50+ defects."
        ),
        "expected_claims": 1
    },
    {
        "name": "Negation",
        "question": (
            "What programming languages "
            "does the candidate know?"
        ),
        "answer": (
            "The candidate knows Python "
            "but does not know Rust."
        ),
        "expected_claims": 1
    },
    {
        "name": "Uncertainty",
        "question": (
            "What programming languages "
            "does the candidate know?"
        ),
        "answer": (
            "The candidate knows Python "
            "and possibly Rust."
        ),
        "expected_claims": 1
    },
    {
        "name": "Exact abstention",
        "question": (
            "Which medical school did "
            "the candidate attend?"
        ),
        "answer": "Not stated.",
        "expected_claims": 0
    },
    {
        "name": "Mixed abstention",
        "question": (
            "What programming languages "
            "does the candidate know?"
        ),
        "answer": (
            "The candidate knows Python. "
            "The document does not mention "
            "other languages."
        ),
        "expected_claims": 0
    }
]


def save_report(report):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    path = (
        REPORT_DIR
        / f"claim_extraction_{timestamp}.json"
    )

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

    extractor = ClaimExtractor()

    records = []

    print("=" * 70)
    print("ATOMIC CLAIM EXTRACTION EXPERIMENT")
    print("=" * 70)

    for experiment in EXPERIMENTS:

        print("\n" + "-" * 70)

        print(
            "Experiment:",
            experiment["name"]
        )

        print(
            "Question:",
            experiment["question"]
        )

        print(
            "Original answer:",
            experiment["answer"]
        )

        start = time.perf_counter()

        result = extractor.extract(
            experiment["question"],
            experiment["answer"]
        )

        elapsed = (
            time.perf_counter() - start
        )

        correct_count = (
            result["claim_count"]
            == experiment["expected_claims"]
        )

        print(
            "Question type:",
            result["question_type"]
        )

        print(
            "Expected claims:",
            experiment["expected_claims"]
        )

        print(
            "Extracted claims:",
            result["claim_count"]
        )

        print(
            "Abstained:",
            result["abstained"]
        )

        print(
            "Requires review:",
            result["requires_review"]
        )

        for claim in result["claims"]:

            print(
                f"  {claim['claim_id']}: "
                f"{claim['text']}"
            )

        print(
            "Count check:",
            "PASS" if correct_count else "FAIL"
        )

        print(
            "Extraction latency:",
            f"{elapsed * 1000:.4f} ms"
        )

        records.append({
            **experiment,
            **result,
            "correct_count": correct_count,
            "latency_seconds": elapsed
        })

    passed = sum(
        record["correct_count"]
        for record in records
    )

    total_claims = sum(
        record["claim_count"]
        for record in records
    )

    mean_latency = sum(
        record["latency_seconds"]
        for record in records
    ) / len(records)

    summary = {
        "experiments": len(records),
        "correct_claim_counts": passed,
        "claim_count_accuracy": (
            passed / len(records)
        ),
        "total_claims": total_claims,
        "mean_latency_seconds": mean_latency
    }

    print("\n" + "=" * 70)
    print("FINAL EXTRACTION SUMMARY")
    print("=" * 70)

    print(
        "Experiments:",
        len(records)
    )

    print(
        "Correct claim counts:",
        f"{passed}/{len(records)}"
    )

    print(
        "Claim count accuracy:",
        f"{passed / len(records) * 100:.2f}%"
    )

    print(
        "Total claims extracted:",
        total_claims
    )

    print(
        "Mean extraction latency:",
        f"{mean_latency * 1000:.4f} ms"
    )

    save_report({
        "summary": summary,
        "records": records
    })

    print("\nCLAIM EXTRACTION COMPLETE!")


if __name__ == "__main__":

    main()