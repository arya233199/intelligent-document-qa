
import json

from pathlib import Path
from datetime import datetime, timezone

from llm_client import LLMClient

from prompt_experiment import (
    run_experiment,
    print_summary,
    STRATEGIES,
    QUESTIONS,
    CONTEXT
)


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

REPORT_DIR = BASE_DIR / "prompt_results"

MODEL_NAME = "qwen2.5:1.5b"

TEMPERATURE = 0.0

MAX_TOKENS = 64


# ==========================================
# SAVE MODEL COMPARISON REPORT
# ==========================================

def save_report(results):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S_%f")

    report_path = (
        REPORT_DIR
        / f"qwen_experiment_{timestamp}.json"
    )

    report = {
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "model": MODEL_NAME,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "context": CONTEXT,
        "strategies": STRATEGIES,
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

    print("\nReport saved:")

    print(report_path)


# ==========================================
# MAIN
# ==========================================

def main():

    print("=" * 60)

    print("LLM MODEL COMPARISON EXPERIMENT")

    print("=" * 60)

    client = LLMClient(
        model_name=MODEL_NAME,
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS
    )

    client.check_connection()

    print("\nModel:", client.model_name)

    print("Strategies:", len(STRATEGIES))

    print("Questions:", len(QUESTIONS))

    print(
        "Total experiments:",
        len(STRATEGIES) * len(QUESTIONS)
    )

    results = run_experiment(client)

    print_summary(results)

    save_report(results)

    print("\nModel experiment completed!")


if __name__ == "__main__":

    main()
