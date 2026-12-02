
import json
import statistics

from datetime import datetime, timezone

from main import (
    BASE_DIR,
    MODEL_NAME,
    LLM_MODEL,
    TOP_K,
    SIMILARITY_THRESHOLD,
    load_or_build_index
)

from embeddings import EmbeddingEngine
from retriever import Retriever
from llm_client import LLMClient
from rag_pipeline import RAGPipeline


REPORT_DIR = BASE_DIR / "generation_results"


QUESTIONS = [
    {
        "question": (
            "What programming languages "
            "does the candidate know?"
        ),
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
            "Which medical school did "
            "the candidate attend?"
        ),
        "answerable": False
    }
]


CONFIGURATIONS = [
    {
        "name": "A - Existing baseline",
        "temperature": 0.0,
        "repeat_penalty": None
    },
    {
        "name": "B - No penalty",
        "temperature": 0.0,
        "repeat_penalty": 1.0
    },
    {
        "name": "C - Moderate penalty",
        "temperature": 0.0,
        "repeat_penalty": 1.2
    },
    {
        "name": "D - Stronger penalty",
        "temperature": 0.0,
        "repeat_penalty": 1.3
    },
    {
        "name": "E - Temperature variation",
        "temperature": 0.2,
        "repeat_penalty": 1.2
    }
]


# ==========================================
# MANUAL ANSWER EVALUATION
# ==========================================

def evaluate_answer():

    while True:

        print("\nWas the answer correct?")

        print("1 - Correct")

        print("0 - Incorrect")

        choice = input(
            "Your evaluation: "
        ).strip()

        if choice in ["0", "1"]:

            return int(choice)

        print("Please enter 0 or 1.")


# ==========================================
# REPETITION DETECTION
# ==========================================

def calculate_repetition_ratio(
    text,
    n=4
):

    words = text.lower().split()

    if len(words) < n:

        return 0.0

    ngrams = [
        tuple(words[i:i + n])
        for i in range(len(words) - n + 1)
    ]

    unique_ngrams = set(ngrams)

    ratio = 1 - (
        len(unique_ngrams)
        / len(ngrams)
    )

    return ratio


# ==========================================
# RUN EXPERIMENTS
# ==========================================

def run_experiments(retriever):

    all_results = []

    for config in CONFIGURATIONS:

        print("\n" + "=" * 60)

        print(config["name"])

        print("=" * 60)

        client = LLMClient(
            model_name=LLM_MODEL,
            temperature=config["temperature"],
            repeat_penalty=config["repeat_penalty"],
            max_tokens=128,
            context_window=2048
        )

        pipeline = RAGPipeline(
            retriever=retriever,
            llm_client=client,
            top_k=TOP_K,
            similarity_threshold=SIMILARITY_THRESHOLD
        )

        config_results = []

        for item in QUESTIONS:

            question = item["question"]

            print("\nQuestion:", question)

            print("Generating response...")

            result = pipeline.answer(question)

            performance = result["performance"]

            repetition = calculate_repetition_ratio(
                result["answer"]
            )

            truncated = (
                performance.get("done_reason")
                == "length"
            )

            print("\nAnswer:")

            print(result["answer"])

            print("\nStatus:", result["status"])

            print(
                "LLM called:",
                result["llm_called"]
            )

            print(
                f"Latency: "
                f"{performance['total_seconds']:.4f} s"
            )

            print(
                "Output tokens:",
                performance["output_tokens"]
            )

            print(
                f"Repetition ratio: "
                f"{repetition * 100:.2f}%"
            )

            print("Truncated:", truncated)

            print("\nRetrieved evidence:")

            for source in result["sources"]:

                print(
                    f"\n[Source {source['source_id']}]"
                )

                print(source["text"])

            correct = evaluate_answer()

            config_results.append({
                "question": question,
                "answerable": item["answerable"],
                "answer": result["answer"],
                "correct": correct,
                "status": result["status"],
                "llm_called": result["llm_called"],
                "latency": performance["total_seconds"],
                "output_tokens": performance["output_tokens"],
                "repetition_ratio": repetition,
                "truncated": truncated
            })


        # Only include actual LLM calls
        # in generation performance statistics.

        generated = [
            item
            for item in config_results
            if item["llm_called"]
        ]

        accuracy = statistics.mean(
            item["correct"]
            for item in config_results
        )

        mean_latency = (
            statistics.mean(
                item["latency"]
                for item in generated
            )
            if generated else 0
        )

        mean_repetition = (
            statistics.mean(
                item["repetition_ratio"]
                for item in generated
            )
            if generated else 0
        )

        mean_tokens = (
            statistics.mean(
                item["output_tokens"]
                for item in generated
            )
            if generated else 0
        )

        all_results.append({
            "configuration": config,
            "accuracy": accuracy,
            "mean_latency": mean_latency,
            "mean_repetition": mean_repetition,
            "mean_output_tokens": mean_tokens,
            "truncated_answers": sum(
                item["truncated"]
                for item in generated
            ),
            "results": config_results
        })

    return all_results


# ==========================================
# PRINT EXPERIMENT SUMMARY
# ==========================================

def print_summary(results):

    print("\n" + "=" * 95)

    print("GENERATION EXPERIMENT SUMMARY")

    print("=" * 95)

    print(
        f"{'Configuration':<30}"
        f"{'Accuracy':>12}"
        f"{'Latency':>12}"
        f"{'Repeat %':>12}"
        f"{'Tokens':>12}"
        f"{'Truncated':>12}"
    )

    print("-" * 95)

    for item in results:

        name = item["configuration"]["name"]

        print(
            f"{name:<30}"
            f"{item['accuracy'] * 100:>11.2f}%"
            f"{item['mean_latency']:>10.2f} s"
            f"{item['mean_repetition'] * 100:>11.2f}%"
            f"{item['mean_output_tokens']:>12.2f}"
            f"{item['truncated_answers']:>12}"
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
        / f"generation_{timestamp}.json"
    )

    report = {
        "model": LLM_MODEL,
        "top_k": TOP_K,
        "similarity_threshold": SIMILARITY_THRESHOLD,
        "configurations": CONFIGURATIONS,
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

    print("RAG GENERATION OPTIMISATION")

    print("=" * 60)

    client = LLMClient(
        model_name=LLM_MODEL
    )

    client.check_connection()

    print("\nOllama connection successful.")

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

    print("\nModel:", LLM_MODEL)

    print(
        "Configurations:",
        len(CONFIGURATIONS)
    )

    print("Questions:", len(QUESTIONS))

    print(
        "Total experiments:",
        len(CONFIGURATIONS) * len(QUESTIONS)
    )

    results = run_experiments(retriever)

    print_summary(results)

    save_report(results)

    print("\nExperiment completed successfully!")


if __name__ == "__main__":

    main()
