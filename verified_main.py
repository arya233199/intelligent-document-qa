import time

import requests

from advanced_prompt_experiment import build_retriever
from llm_client import LLMClient
from nli_engine import NLIEngine
from semantic_validator import SemanticValidator
from verified_rag_pipeline import VerifiedRAGPipeline


LLM_MODEL = "qwen2.5:1.5b"

TOP_K = 3

RERANKER_THRESHOLD = -10.564126

SEMANTIC_THRESHOLD = 0.20

ENTAILMENT_THRESHOLD = 0.80

TEMPERATURE = 0.0

REPEAT_PENALTY = 1.2

CONTEXT_WINDOW = 2048

MAX_OUTPUT_TOKENS = 128

MAX_CONTEXT_CHARS = 4000

MAX_RETRIES = 1

DEBUG_MODE = False


def display_response(result):
    print("\n" + "=" * 70)
    print("VERIFIED RAG RESPONSE")
    print("=" * 70)

    print("\nQuestion:", result["question"])
    print("\nAnswer:", result["answer"])

    print("\nStatus:", result["status"])
    print("Reason:", result.get("reason"))

    print("LLM called:", result["llm_called"])

    print(
        "Generation attempts:",
        result["generation_attempts"]
    )

    print("Retries:", result["retry_count"])

    print(
        "Semantic checks:",
        result.get("semantic_checks", 0)
    )

    print(
        "NLI calls:",
        result.get("nli_calls", 0)
    )

    print("\n" + "-" * 70)
    print("VALIDATION HISTORY")
    print("-" * 70)

    for item in result.get(
        "validation_history",
        []
    ):
        validation = item["validation"]

        print("\nAttempt:", item["attempt"])
        print("Generated answer:", item["answer"])
        print("Accepted:", item["accepted"])

        structural = validation.get("structural")

        if structural is not None:
            print(
                "Structural validation:",
                structural["valid"]
            )

        semantic = validation.get("semantic")

        if semantic is not None:
            print(
                "Semantic validation:",
                semantic["valid"]
            )

            print(
                "Semantic status:",
                semantic["status"]
            )

            prediction = semantic.get("nli")

            if prediction is not None:
                print(
                    "NLI classification:",
                    prediction["label"]
                )

                print(
                    "Entailment:",
                    f"{prediction['entailment']:.4%}"
                )

        for issue in validation.get("issues", []):
            print("Issue:", issue)

    print("\n" + "-" * 70)
    print("RETRIEVED SOURCES")
    print("-" * 70)

    sources = result.get("sources", [])

    if not sources:
        print("No sources returned.")

    for source in sources:
        print(
            "\nChunk:",
            source.get("chunk_id")
        )

        print(
            "Document:",
            source.get("document")
        )

        print(
            "Page:",
            source.get("page_number")
        )

        score = source.get("reranker_score")

        if score is not None:
            print(
                "Reranker score:",
                f"{score:.4f}"
            )

        if DEBUG_MODE:
            print("Evidence:", source.get("text"))

    print("\n" + "-" * 70)
    print("PERFORMANCE")
    print("-" * 70)

    for name, value in result.get(
        "performance",
        {}
    ).items():

        if isinstance(value, float):
            print(f"{name}: {value:.4f}")
        else:
            print(f"{name}: {value}")

    print("=" * 70)


def question_loop(pipeline):
    print("\nSystem ready.")
    print("Type exit to close the application.")

    while True:
        try:
            question = input("\nYour question: ").strip()

            if question.lower() in {"exit", "quit"}:
                print("Application closed.")
                break

            if not question:
                continue

            result = pipeline.answer(question)

            display_response(result)

        except KeyboardInterrupt:
            print("\nApplication closed.")
            break

        except (
            requests.RequestException,
            ValueError,
            TypeError,
            RuntimeError
        ) as error:

            print("\nError:", error)


def main():
    startup_start = time.perf_counter()

    print("=" * 70)
    print("INTELLIGENT DOCUMENT QA")
    print("VERIFIED RAG PIPELINE")
    print("=" * 70)

    print("\nInitialising LLM client...")

    llm_client = LLMClient(
        model_name=LLM_MODEL,
        temperature=TEMPERATURE,
        repeat_penalty=REPEAT_PENALTY,
        context_window=CONTEXT_WINDOW,
        max_tokens=MAX_OUTPUT_TOKENS
    )

    llm_client.check_connection()

    print("\nInitialising hybrid retriever...")

    retriever = build_retriever()

    print("\nInitialising NLI engine...")

    nli_engine = NLIEngine(
        batch_size=4,
        max_length=512,
        device="cpu"
    )

    semantic_validator = SemanticValidator(
        nli_engine=nli_engine,
        entailment_threshold=ENTAILMENT_THRESHOLD
    )

    pipeline = VerifiedRAGPipeline(
        retriever=retriever,
        llm_client=llm_client,
        semantic_validator=semantic_validator,
        top_k=TOP_K,
        reranker_threshold=RERANKER_THRESHOLD,
        semantic_threshold=SEMANTIC_THRESHOLD,
        max_context_chars=MAX_CONTEXT_CHARS,
        max_retries=MAX_RETRIES,
        use_secondary_guard=True
    )

    startup_seconds = (
        time.perf_counter() - startup_start
    )

    print(
        "\nStartup completed in:",
        f"{startup_seconds:.4f}s"
    )

    question_loop(pipeline)


if __name__ == "__main__":
    main()