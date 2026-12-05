import time

import requests

from advanced_prompt_experiment import build_retriever

from llm_client import LLMClient
from nli_engine import NLIEngine

from final_rag_pipeline import FinalRAGPipeline


LLM_MODEL = "qwen2.5:1.5b"

TOP_K = 3

RERANKER_THRESHOLD = -10.564126

SEMANTIC_THRESHOLD = 0.20

ENTAILMENT_THRESHOLD = 0.80

CONTRADICTION_THRESHOLD = 0.80

MAX_EVIDENCE_UNITS = 5

MIN_RETAINED_RATIO = 0.50

TEMPERATURE = 0.0

REPEAT_PENALTY = 1.2

CONTEXT_WINDOW = 2048

MAX_OUTPUT_TOKENS = 128

MAX_CONTEXT_CHARS = 4000

MAX_RETRIES = 1

DEBUG_MODE = False


def build_pipeline():

    start = time.perf_counter()

    print("=" * 70)
    print("INTELLIGENT DOCUMENT QUESTION-ANSWERING SYSTEM")
    print("FINAL CHAPTER 7 ARCHITECTURE")
    print("=" * 70)

    print("\nConnecting to Ollama...")

    llm_client = LLMClient(
        model_name=LLM_MODEL,
        temperature=TEMPERATURE,
        repeat_penalty=REPEAT_PENALTY,
        context_window=CONTEXT_WINDOW,
        max_tokens=MAX_OUTPUT_TOKENS
    )

    llm_client.check_connection()

    print("\nLoading hybrid retrieval system...")

    retriever = build_retriever()

    print("\nLoading NLI verification model...")

    nli_engine = NLIEngine(
        batch_size=4,
        max_length=512,
        device="cpu"
    )

    print("\nInitialising final RAG pipeline...")

    pipeline = FinalRAGPipeline(
        retriever=retriever,
        llm_client=llm_client,
        nli_engine=nli_engine,
        top_k=TOP_K,
        reranker_threshold=RERANKER_THRESHOLD,
        semantic_threshold=SEMANTIC_THRESHOLD,
        entailment_threshold=ENTAILMENT_THRESHOLD,
        contradiction_threshold=CONTRADICTION_THRESHOLD,
        max_evidence_units=MAX_EVIDENCE_UNITS,
        min_retained_ratio=MIN_RETAINED_RATIO,
        max_context_chars=MAX_CONTEXT_CHARS,
        max_retries=MAX_RETRIES,
        use_secondary_guard=True
    )

    startup_seconds = (
        time.perf_counter() - start
    )

    print("\nSystem ready!")

    print(
        "Startup time:",
        f"{startup_seconds:.4f} seconds"
    )

    return pipeline


def display_response(result):

    print("\n" + "=" * 70)

    print("QUESTION")

    print(result["question"])

    print("\nANSWER")

    print(result["answer"])

    print("\nSTATUS:", result["status"])

    print("REASON:", result.get("reason"))

    print("LLM called:", result["llm_called"])

    print(
        "Generation attempts:",
        result.get("generation_attempts", 0)
    )

    print(
        "Retries:",
        result.get("retry_count", 0)
    )

    print(
        "Answer repaired:",
        result.get("repaired", False)
    )

    print(
        "Unified verification checks:",
        result.get("unified_checks", 0)
    )

    print(
        "NLI pairs evaluated:",
        result.get("nli_pairs", 0)
    )

    history = result.get(
        "validation_history",
        []
    )

    if history:

        print("\nVERIFICATION HISTORY")

        for attempt in history:

            print("\nAttempt:", attempt["attempt"])

            print(
                "Generated answer:",
                attempt["answer"]
            )

            print(
                "Accepted:",
                attempt["accepted"]
            )

            unified = attempt["validation"].get(
                "unified"
            )

            if unified is None:
                continue

            print(
                "Verification status:",
                unified["status"]
            )

            print(
                "Supported claims:",
                f"{unified['supported_claims']}"
                f"/{unified['total_claims']}"
            )

            for claim_result in unified["claim_results"]:

                print(
                    " -",
                    claim_result["claim"]["text"]
                )

                print(
                    "   Status:",
                    claim_result["status"]
                )

                print(
                    "   Method:",
                    claim_result["method"]
                )

                print(
                    "   Reason:",
                    claim_result["reason"]
                )

                if DEBUG_MODE:

                    print(
                        "   Evidence:",
                        claim_result["evidence"]
                    )

    sources = result.get("sources", [])

    if sources:

        print("\nRETRIEVED SOURCES")

        for source in sources:

            print(
                f" - {source['document']}"
                f" | Page {source['page_number']}"
                f" | {source['chunk_id']}"
            )

            if DEBUG_MODE:

                print(source.get("text", ""))

    print("\nPERFORMANCE")

    for key, value in result["performance"].items():

        if isinstance(value, float):

            print(
                f"{key}: {value:.4f}"
            )

        else:

            print(
                f"{key}: {value}"
            )

    print("=" * 70)


def question_loop(pipeline):

    print("\nAsk a question about your document.")

    print("Type exit to close the application.")

    while True:

        try:

            question = input(
                "\nQuestion: "
            ).strip()

            if question.lower() in {
                "exit",
                "quit"
            }:

                print("Application closed.")

                break

            if not question:

                print("Please enter a question.")

                continue

            result = pipeline.answer(
                question
            )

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

            print(
                "\nError:",
                error
            )


def main():

    pipeline = build_pipeline()

    question_loop(pipeline)


if __name__ == "__main__":

    main()