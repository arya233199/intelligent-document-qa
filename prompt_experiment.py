
import json
import statistics

from pathlib import Path
from datetime import datetime, timezone

from llm_client import LLMClient


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

REPORT_DIR = BASE_DIR / "prompt_results"

CONTEXT = (
    "The candidate completed an MSc in Data Science "
    "at Technological University Dublin."
)

QUESTIONS = [
    {
        "id": 1,
        "question": (
            "What is the candidate's "
            "highest qualification?"
        ),
        "answerable": True
    },
    {
        "id": 2,
        "question": (
            "Which university did "
            "the candidate attend?"
        ),
        "answerable": True
    },
    {
        "id": 3,
        "question": (
            "Which medical school did "
            "the candidate attend?"
        ),
        "answerable": False
    }
]


# ==========================================
# PROMPT STRATEGIES
# ==========================================

STRATEGIES = [
    {
        "name": "A - No system prompt",
        "system_prompt": None,
        "prefix": ""
    },
    {
        "name": "B - Simple instructions",
        "system_prompt": (
            "Read the context and answer the question. "
            "If the answer is missing, say Not stated."
        ),
        "prefix": ""
    },
    {
        "name": "C - Extraction instructions",
        "system_prompt": (
            "Extract the answer from the context. "
            "Use a short phrase from the context. "
            "If no answer exists, say Not stated."
        ),
        "prefix": ""
    },
    {
        "name": "D - Few-shot prompting",
        "system_prompt": (
            "Follow the examples and answer "
            "the final question."
        ),
        "prefix": (
            "Example 1:\n"
            "Context: John knows Python.\n"
            "Question: What language does John know?\n"
            "Answer: Python.\n\n"
            "Example 2:\n"
            "Context: John knows Python.\n"
            "Question: Does John know Java?\n"
            "Answer: Not stated.\n\n"
        )
    },
    {
        "name": "E - Original restrictive prompt",
        "system_prompt": (
            "You are a document question-answering assistant. "
            "Answer using only the supplied context. "
            "If the answer is not present, respond with "
            "'The document does not contain this information.' "
            "Keep your answer concise."
        ),
        "prefix": ""
    }
]


# ==========================================
# BUILD PROMPT
# ==========================================

def build_prompt(strategy, question):

    prompt = (
        strategy["prefix"]
        + "Context:\n"
        + CONTEXT
        + "\n\nQuestion:\n"
        + question
    )

    return prompt


# ==========================================
# MANUAL EVALUATION
# ==========================================

def evaluate_answer():

    while True:

        print("\nWas the answer correct?")

        print("1 - Correct")

        print("0 - Incorrect")

        choice = input("Your evaluation: ").strip()

        if choice in ["0", "1"]:

            return int(choice)

        print("Please enter 0 or 1.")


# ==========================================
# RUN EXPERIMENT
# ==========================================

def run_experiment(client):

    all_results = []

    for strategy in STRATEGIES:

        print("\n" + "=" * 60)

        print(strategy["name"])

        print("=" * 60)

        strategy_results = []

        for item in QUESTIONS:

            prompt = build_prompt(
                strategy,
                item["question"]
            )

            print("\nQuestion:", item["question"])

            print("Answerable:", item["answerable"])

            print("Generating response...")

            result = client.generate(
                prompt,
                system_prompt=strategy["system_prompt"]
            )

            print("\nModel answer:")

            print(result["answer"])

            print(
                f"\nLatency: "
                f"{result['latency_seconds']:.4f} s"
            )

            print(
                "Input tokens:",
                result["input_tokens"]
            )

            print(
                "Output tokens:",
                result["output_tokens"]
            )

            correct = evaluate_answer()

            strategy_results.append({
                "question": item["question"],
                "answerable": item["answerable"],
                "answer": result["answer"],
                "correct": correct,
                "latency_seconds": result["latency_seconds"],
                "input_tokens": result["input_tokens"],
                "output_tokens": result["output_tokens"]
            })

        accuracy = statistics.mean(
            item["correct"]
            for item in strategy_results
        )

        mean_latency = statistics.mean(
            item["latency_seconds"]
            for item in strategy_results
        )

        all_results.append({
            "strategy": strategy["name"],
            "accuracy": accuracy,
            "mean_latency_seconds": mean_latency,
            "results": strategy_results
        })

    return all_results


# ==========================================
# PRINT SUMMARY
# ==========================================

def print_summary(results):

    print("\n" + "=" * 75)

    print("PROMPT EXPERIMENT SUMMARY")

    print("=" * 75)

    print(
        f"{'Strategy':<40}"
        f"{'Accuracy':>12}"
        f"{'Latency':>15}"
    )

    print("-" * 75)

    for item in results:

        print(
            f"{item['strategy']:<40}"
            f"{item['accuracy'] * 100:>11.2f}%"
            f"{item['mean_latency_seconds']:>13.2f} s"
        )

    best = max(
        results,
        key=lambda item: (
            item["accuracy"],
            -item["mean_latency_seconds"]
        )
    )

    print("\nBest observed strategy:")

    print(best["strategy"])

    print(
        f"Accuracy: "
        f"{best['accuracy'] * 100:.2f}%"
    )

    print(
        "Independent validation is required."
    )


# ==========================================
# SAVE REPORT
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
        / f"prompt_experiment_{timestamp}.json"
    )

    report = {
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "model": "llama3.2:1b",
        "temperature": 0.0,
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

    print("LLM PROMPT ENGINEERING EXPERIMENT")

    print("=" * 60)

    client = LLMClient(
        temperature=0.0,
        max_tokens=64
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

    print("\nExperiment completed successfully!")


if __name__ == "__main__":

    main()
