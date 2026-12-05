
import json
import time

from pathlib import Path
from datetime import datetime

from main import (
    MODEL_NAME,
    LLM_MODEL,
    load_or_build_index
)

from embeddings import EmbeddingEngine
from retriever import Retriever
from keyword_retriever import KeywordRetriever
from hybrid_retriever import HybridRetriever
from reranker import Reranker, RerankedRetriever
from context_builder import ContextBuilder
from prompt_builder import PromptBuilder
from llm_client import LLMClient
from output_validator import OutputValidator


BASE_DIR = Path(__file__).resolve().parent

REPORT_DIR = BASE_DIR / "prompt_results"


STRATEGIES = {

    "A - Baseline": (
        PromptBuilder.DEFAULT_SYSTEM_PROMPT
    ),

    "B - Detailed": (
        PromptBuilder.ADVANCED_SYSTEM_PROMPT
    ),

    "C - Focused": (
        "Answer the question using only the context. "
        "Return only the requested information. "
        "Exclude unrelated categories and details. "
        "Check all sources before answering. "
        "If the answer is absent, say Not stated."
    ),

    "D - Few Shot": (
        "Answer only from the context. "
        "Return concise and relevant information.\n\n"

        "Example 1:\n"
        "Context: Skills: Ruby, Go, Docker, REST APIs.\n"
        "Question: Which programming languages are listed?\n"
        "Answer: Ruby and Go.\n\n"

        "Example 2:\n"
        "Context: The application uses MySQL "
        "for storing records.\n"
        "Question: Which database technology is used?\n"
        "Answer: MySQL.\n\n"

        "Example 3:\n"
        "Context: The candidate studied engineering.\n"
        "Question: What is the candidate's favourite food?\n"
        "Answer: Not stated.\n\n"

        "Now answer the actual question using "
        "only its supplied context."
    )
}


QUESTIONS = [

    {
        "question": (
            "What programming languages "
            "does the candidate know?"
        ),
        "expected": (
            "Python, Java, JavaScript and SQL only."
        )
    },

    {
        "question": (
            "Which vector database technology "
            "was used in the IT support project?"
        ),
        "expected": "PostgreSQL with pgvector."
    },

    {
        "question": (
            "What is the candidate's highest "
            "educational qualification?"
        ),
        "expected": (
            "MSc Computer Science (Data Science)."
        )
    },

    {
        "question": (
            "Which university did the candidate "
            "attend for their master's degree?"
        ),
        "expected": "Technological University Dublin."
    },

    {
        "question": (
            "What accuracy did the multimodal "
            "satellite classification model achieve?"
        ),
        "expected": "93.12%."
    },

    {
        "question": (
            "Which medical school did "
            "the candidate attend?"
        ),
        "expected": "Not stated."
    }
]


def build_retriever():

    embedding_engine = EmbeddingEngine(
        model_name=MODEL_NAME
    )

    vector_store = load_or_build_index(
        embedding_engine
    )

    semantic = Retriever(
        embedding_engine,
        vector_store
    )

    keyword = KeywordRetriever(
        vector_store.metadata,
        k1=1.5,
        b=0.75
    )

    hybrid = HybridRetriever(
        semantic_retriever=semantic,
        keyword_retriever=keyword,
        candidate_k=10,
        rrf_k=60,
        semantic_weight=0.5,
        remove_stop_words=False
    )

    reranker = Reranker(
        model_name=(
            "cross-encoder/ms-marco-MiniLM-L-6-v2"
        ),
        batch_size=4,
        max_length=512,
        device="cpu"
    )

    return RerankedRetriever(
        retriever=hybrid,
        reranker=reranker,
        candidate_k=10
    )


def prepare_contexts(retriever):

    builder = ContextBuilder(
        max_context_chars=4000
    )

    prepared = []

    for item in QUESTIONS:

        question = item["question"]

        chunks = retriever.retrieve(
            question,
            top_k=3
        )

        context_result = builder.build(
            chunks
        )

        if not context_result["context"]:

            raise RuntimeError(
                f"No context for: {question}"
            )

        prepared.append({
            "question": question,
            "expected": item["expected"],
            "context": context_result["context"],
            "sources": context_result["sources"]
        })

        print("\n" + "=" * 65)

        print("QUESTION:", question)

        print("EXPECTED:", item["expected"])

        print("\nACTUAL CONTEXT:")

        print(context_result["context"])

    return prepared


def run_experiment(llm, prepared):

    validator = OutputValidator()

    results = []

    for name, system_prompt in STRATEGIES.items():

        print("\n" + "=" * 65)

        print("STRATEGY:", name)

        print("=" * 65)

        builder = PromptBuilder(
            system_prompt=system_prompt
        )

        for item in prepared:

            prompt = builder.build(
                item["question"],
                item["context"]
            )

            start = time.perf_counter()

            response = llm.generate(
                prompt["user_prompt"],
                system_prompt=prompt["system_prompt"]
            )

            elapsed = (
                time.perf_counter() - start
            )

            validation = validator.validate(
                response["answer"],
                response.get("done_reason")
            )

            result = {
                "strategy": name,
                "question": item["question"],
                "expected": item["expected"],
                "answer": response["answer"],
                "latency_seconds": elapsed,
                "input_tokens": response["input_tokens"],
                "output_tokens": response["output_tokens"],
                "validation": validation,
                "correct": None
            }

            results.append(result)

            print("\nQuestion:", item["question"])

            print("Expected:", item["expected"])

            print("Actual:", response["answer"])

            print(
                "Latency:",
                f"{elapsed:.4f}s"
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
                "Structurally valid:",
                validation["valid"]
            )

            print("-" * 65)

    return results


def print_summary(results):

    print("\n" + "=" * 80)

    print("PROMPT EXPERIMENT SUMMARY")

    print("=" * 80)

    for name in STRATEGIES:

        records = [
            result
            for result in results
            if result["strategy"] == name
        ]

        print("\n", name)

        for record in records:

            print(
                "\nQuestion:",
                record["question"]
            )

            print(
                "Expected:",
                record["expected"]
            )

            print(
                "Actual:",
                record["answer"]
            )

        mean_latency = sum(
            record["latency_seconds"]
            for record in records
        ) / len(records)

        mean_tokens = sum(
            record["output_tokens"]
            for record in records
        ) / len(records)

        print(
            "\nMean latency:",
            f"{mean_latency:.4f}s"
        )

        print(
            "Mean output tokens:",
            f"{mean_tokens:.2f}"
        )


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
        / f"advanced_prompt_{timestamp}.json"
    )

    report = {
        "timestamp": timestamp,
        "model": LLM_MODEL,
        "temperature": 0.0,
        "repeat_penalty": 1.2,
        "strategies": STRATEGIES,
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

    print("=" * 65)

    print("ADVANCED PROMPT OPTIMISATION")

    print("=" * 65)

    llm = LLMClient(
        model_name=LLM_MODEL,
        temperature=0.0,
        context_window=2048,
        max_tokens=128,
        repeat_penalty=1.2
    )

    llm.check_connection()

    retriever = build_retriever()

    prepared = prepare_contexts(
        retriever
    )

    print("\nWarming up LLM...")

    llm.generate(
        "Reply with OK."
    )

    results = run_experiment(
        llm,
        prepared
    )

    print_summary(results)

    save_report(
        results,
        prepared
    )

    print("\nEXPERIMENT COMPLETE!")


if __name__ == "__main__":

    main()
