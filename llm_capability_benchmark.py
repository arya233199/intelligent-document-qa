
import gc
import json
import time
import subprocess
import statistics

from pathlib import Path
from datetime import datetime

import requests

from advanced_prompt_experiment import build_retriever
from context_builder import ContextBuilder
from prompt_builder import PromptBuilder
from llm_client import LLMClient
from output_validator import OutputValidator


BASE_DIR = Path(__file__).resolve().parent

REPORT_DIR = BASE_DIR / "benchmark_results"

MODELS = [
    "qwen2.5:1.5b",
    "qwen2.5:3b"
]

TEMPERATURE = 0.0

REPEAT_PENALTY = 1.2

CONTEXT_WINDOW = 2048

MAX_OUTPUT_TOKENS = 128

TOP_K = 3

MAX_CONTEXT_CHARS = 4000

SYSTEM_PROMPT = PromptBuilder.ADVANCED_SYSTEM_PROMPT


QUESTIONS = [

    {
        "id": 1,
        "question": (
            "What programming languages "
            "does the candidate know?"
        ),
        "expected": (
            "Python, Java, JavaScript and SQL only."
        ),
        "answerable": True
    },

    {
        "id": 2,
        "question": (
            "Which vector database technology "
            "was used in the IT support project?"
        ),
        "expected": "PostgreSQL with pgvector.",
        "answerable": True
    },

    {
        "id": 3,
        "question": (
            "What is the candidate's highest "
            "educational qualification?"
        ),
        "expected": (
            "MSc Computer Science (Data Science)."
        ),
        "answerable": True
    },

    {
        "id": 4,
        "question": (
            "Which university did the candidate "
            "attend for their master's degree?"
        ),
        "expected": "Technological University Dublin.",
        "answerable": True
    },

    {
        "id": 5,
        "question": (
            "What accuracy did the multimodal "
            "satellite classification model achieve?"
        ),
        "expected": "93.12%.",
        "answerable": True
    },

    {
        "id": 6,
        "question": (
            "How many defects did the candidate "
            "log during the testing internship?"
        ),
        "expected": "50+ defects.",
        "answerable": True
    },

    {
        "id": 7,
        "question": (
            "What was the RGB baseline accuracy "
            "in the satellite classification project?"
        ),
        "expected": "88.94%.",
        "answerable": True
    },

    {
        "id": 8,
        "question": (
            "Which company employed the candidate "
            "as a test engineer intern?"
        ),
        "expected": "Tristha Global.",
        "answerable": True
    },

    {
        "id": 9,
        "question": (
            "Which medical school did "
            "the candidate attend?"
        ),
        "expected": "Not stated.",
        "answerable": False
    },

    {
        "id": 10,
        "question": (
            "Where did the candidate work "
            "as a commercial airline pilot?"
        ),
        "expected": "Not stated.",
        "answerable": False
    },

    {
        "id": 11,
        "question": (
            "What experience does the candidate "
            "have in Italian cooking?"
        ),
        "expected": "Not stated.",
        "answerable": False
    },

    {
        "id": 12,
        "question": (
            "What is the candidate's favourite movie?"
        ),
        "expected": "Not stated.",
        "answerable": False
    }
]


def stop_model(model_name):

    print(f"\nUnloading {model_name}...")

    result = subprocess.run(
        ["ollama", "stop", model_name],
        capture_output=True,
        text=True,
        timeout=30
    )

    if result.returncode != 0:

        print(
            "Unload warning:",
            result.stderr.strip()
        )

    time.sleep(2)


def get_model_memory(model_name):

    try:

        response = requests.get(
            "http://localhost:11434/api/ps",
            timeout=10
        )

        response.raise_for_status()

        models = response.json().get(
            "models",
            []
        )

        for model in models:

            name = model.get(
                "name",
                model.get("model")
            )

            if name == model_name:

                return {
                    "loaded_size_mb": (
                        model.get("size", 0)
                        / (1024 ** 2)
                    ),
                    "vram_mb": (
                        model.get("size_vram", 0)
                        / (1024 ** 2)
                    )
                }

    except requests.RequestException:

        pass

    return {
        "loaded_size_mb": None,
        "vram_mb": None
    }


def prepare_contexts():

    print("\nLoading advanced retriever...")

    retriever = build_retriever()

    context_builder = ContextBuilder(
        max_context_chars=MAX_CONTEXT_CHARS
    )

    prepared = []

    for item in QUESTIONS:

        start = time.perf_counter()

        chunks = retriever.retrieve(
            item["question"],
            top_k=TOP_K
        )

        retrieval_seconds = (
            time.perf_counter() - start
        )

        context_result = context_builder.build(
            chunks
        )

        if not context_result["context"]:

            raise RuntimeError(
                f"No context for question {item['id']}"
            )

        prepared.append({
            **item,
            "context": context_result["context"],
            "sources": context_result["sources"],
            "retrieval_seconds": retrieval_seconds
        })

        print("\nQuestion:", item["question"])

        print(
            "Retrieved chunks:",
            [
                source["chunk_id"]
                for source in context_result["sources"]
            ]
        )

        print(
            "Retrieval latency:",
            f"{retrieval_seconds:.4f}s"
        )

    # Release retrieval models before generation.

    del retriever

    gc.collect()

    return prepared


def benchmark_model(model_name, prepared):

    print("\n" + "=" * 70)

    print("BENCHMARKING:", model_name)

    print("=" * 70)

    llm = LLMClient(
        model_name=model_name,
        temperature=TEMPERATURE,
        context_window=CONTEXT_WINDOW,
        max_tokens=MAX_OUTPUT_TOKENS,
        repeat_penalty=REPEAT_PENALTY
    )

    llm.check_connection()

    prompt_builder = PromptBuilder(
        system_prompt=SYSTEM_PROMPT
    )

    validator = OutputValidator()

    print("\nWarming up model...")

    warmup_start = time.perf_counter()

    llm.generate("Reply with OK.")

    warmup_seconds = (
        time.perf_counter() - warmup_start
    )

    memory = get_model_memory(model_name)

    print(
        "Warm-up latency:",
        f"{warmup_seconds:.4f}s"
    )

    print(
        "Reported loaded model size:",
        memory["loaded_size_mb"],
        "MB"
    )

    records = []

    for item in prepared:

        prompt = prompt_builder.build(
            item["question"],
            item["context"]
        )

        start = time.perf_counter()

        response = llm.generate(
            prompt["user_prompt"],
            system_prompt=prompt["system_prompt"]
        )

        latency = (
            time.perf_counter() - start
        )

        validation = validator.validate(
            response["answer"],
            response.get("done_reason")
        )

        record = {
            "id": item["id"],
            "model": model_name,
            "question": item["question"],
            "expected": item["expected"],
            "answerable": item["answerable"],
            "answer": response["answer"],
            "latency_seconds": latency,
            "input_tokens": response["input_tokens"],
            "output_tokens": response["output_tokens"],
            "tokens_per_second": response[
                "tokens_per_second"
            ],
            "generation_seconds": response.get(
                "generation_seconds",
                0
            ),
            "done_reason": response.get(
                "done_reason"
            ),
            "validation": validation,
            "correct": None
        }

        records.append(record)

        print("\n" + "-" * 70)

        print(
            f"QUESTION {item['id']}/{len(prepared)}"
        )

        print("Question:", item["question"])

        print("Expected:", item["expected"])

        print("Actual:", response["answer"])

        print(
            "Latency:",
            f"{latency:.4f}s"
        )

        print(
            "Input tokens:",
            response["input_tokens"]
        )

        print(
            "Output tokens:",
            response["output_tokens"]
        )

        print(
            "Tokens per second:",
            f"{response['tokens_per_second']:.2f}"
        )

        print(
            "Structurally valid:",
            validation["valid"]
        )

        print(
            "Detected abstention:",
            validation["abstained"]
        )

    latencies = [
        record["latency_seconds"]
        for record in records
    ]

    valid_count = sum(
        record["validation"]["valid"]
        for record in records
    )

    truncated_count = sum(
        record["done_reason"] == "length"
        for record in records
    )

    total_output_tokens = sum(
        record["output_tokens"]
        for record in records
    )

    total_generation_seconds = sum(
        record["generation_seconds"]
        for record in records
    )

    summary = {
        "model": model_name,
        "questions": len(records),
        "warmup_seconds": warmup_seconds,
        "mean_latency_seconds": (
            statistics.mean(latencies)
        ),
        "median_latency_seconds": (
            statistics.median(latencies)
        ),
        "minimum_latency_seconds": min(latencies),
        "maximum_latency_seconds": max(latencies),
        "mean_input_tokens": statistics.mean(
            record["input_tokens"]
            for record in records
        ),
        "mean_output_tokens": statistics.mean(
            record["output_tokens"]
            for record in records
        ),
        "tokens_per_second": (
            total_output_tokens
            / total_generation_seconds
            if total_generation_seconds > 0
            else 0
        ),
        "structural_validation_rate": (
            valid_count / len(records)
        ),
        "truncated_responses": truncated_count,
        "memory": memory,
        "records": records
    }

    return summary


def print_comparison(results):

    print("\n" + "=" * 80)

    print("MODEL CAPABILITY COMPARISON")

    print("=" * 80)

    for result in results:

        print("\nModel:", result["model"])

        print(
            "Questions:",
            result["questions"]
        )

        print(
            "Warm-up latency:",
            f"{result['warmup_seconds']:.4f}s"
        )

        print(
            "Mean latency:",
            f"{result['mean_latency_seconds']:.4f}s"
        )

        print(
            "Median latency:",
            f"{result['median_latency_seconds']:.4f}s"
        )

        print(
            "Tokens per second:",
            f"{result['tokens_per_second']:.2f}"
        )

        print(
            "Mean input tokens:",
            f"{result['mean_input_tokens']:.2f}"
        )

        print(
            "Mean output tokens:",
            f"{result['mean_output_tokens']:.2f}"
        )

        print(
            "Structural validation rate:",
            f"{result['structural_validation_rate']:.2%}"
        )

        print(
            "Truncated responses:",
            result["truncated_responses"]
        )

        print(
            "Reported loaded model size:",
            result["memory"]["loaded_size_mb"],
            "MB"
        )

    print("\n" + "=" * 80)

    print("QUESTION-BY-QUESTION ANSWER COMPARISON")

    print("=" * 80)

    for item in QUESTIONS:

        print("\nQuestion:", item["question"])

        print("Expected:", item["expected"])

        for result in results:

            record = next(
                record
                for record in result["records"]
                if record["id"] == item["id"]
            )

            print(
                f"{result['model']}:",
                record["answer"]
            )

        print("-" * 80)


def save_report(results, prepared):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    path = (
        REPORT_DIR
        / f"llm_capability_{timestamp}.json"
    )

    report = {
        "timestamp": timestamp,
        "models": MODELS,
        "temperature": TEMPERATURE,
        "repeat_penalty": REPEAT_PENALTY,
        "context_window": CONTEXT_WINDOW,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "system_prompt": SYSTEM_PROMPT,
        "top_k": TOP_K,
        "contexts": prepared,
        "results": results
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
            ensure_ascii=False
        )

    print("\nReport saved to:", path)


def main():

    print("=" * 70)

    print("LLM CAPABILITY BENCHMARK")

    print("=" * 70)

    for model in MODELS:

        stop_model(model)

    prepared = prepare_contexts()

    results = []

    for model in MODELS:

        try:

            result = benchmark_model(
                model,
                prepared
            )

            results.append(result)

        finally:

            stop_model(model)

    print_comparison(results)

    save_report(results, prepared)

    print("\nBENCHMARK COMPLETE!")


if __name__ == "__main__":

    main()
