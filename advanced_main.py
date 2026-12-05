
import time
import requests

from main import (
    PDF_PATH,
    MODEL_NAME,
    LLM_MODEL,
    load_or_build_index
)

from embeddings import EmbeddingEngine
from retriever import Retriever
from keyword_retriever import KeywordRetriever
from hybrid_retriever import HybridRetriever
from reranker import Reranker, RerankedRetriever
from llm_client import LLMClient
from advanced_rag_pipeline import AdvancedRAGPipeline


TOP_K = 3

CANDIDATE_K = 10

RRF_K = 60

SEMANTIC_WEIGHT = 0.5

REMOVE_STOP_WORDS = False

RERANKER_MODEL = (
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

RERANKER_THRESHOLD = -10.564126

SEMANTIC_THRESHOLD = 0.20

USE_SECONDARY_GUARD = True

TEMPERATURE = 0.0

REPEAT_PENALTY = 1.2

CONTEXT_WINDOW = 2048

MAX_OUTPUT_TOKENS = 128

MAX_CONTEXT_CHARS = 4000

MAX_RETRIES = 1

DEBUG_MODE = False


def format_score(value):

    if value is None:

        return "N/A"

    return f"{float(value):.4f}"


def display_response(result):

    print("\n" + "=" * 65)
    print("ANSWER")
    print("=" * 65)

    print(result["answer"])

    print("\nSTATUS:", result["status"])

    if result["reason"]:

        print("Reason:", result["reason"])

    print("LLM called:", result["llm_called"])

    print(
        "Generation attempts:",
        result.get("generation_attempts", 0)
    )

    print(
        "Retries:",
        result.get("retry_count", 0)
    )

    relevance = result["relevance"]

    print("\n" + "-" * 65)
    print("RELEVANCE DIAGNOSTICS")
    print("-" * 65)

    print(
        "Cross-encoder score:",
        format_score(
            relevance["top_reranker_score"]
        )
    )

    print(
        "Cross-encoder threshold:",
        format_score(
            relevance["reranker_threshold"]
        )
    )

    print(
        "Top semantic similarity:",
        format_score(
            relevance["top_similarity"]
        )
    )

    print(
        "Keyword coverage:",
        f"{relevance['keyword_coverage']:.2%}"
    )

    print(
        "Matched terms:",
        relevance["matched_terms"]
    )

    print(
        "Secondary guard triggered:",
        relevance["secondary_guard_triggered"]
    )

    print(
        "Evidence accepted:",
        relevance["accepted"]
    )

    if result["sources"]:

        print("\n" + "-" * 65)
        print("RETRIEVED SOURCES")
        print("-" * 65)

        for source in result["sources"]:

            print(
                f"\nSource {source['source_id']}"
            )

            print(
                "Document:",
                source["document"]
            )

            print(
                "Page:",
                source["page_number"]
            )

            print(
                "Chunk:",
                source["chunk_id"]
            )

            print(
                "Semantic similarity:",
                format_score(
                    source.get("similarity")
                )
            )

            print(
                "BM25 score:",
                format_score(
                    source.get("bm25_score")
                )
            )

            print(
                "RRF score:",
                format_score(
                    source.get("rrf_score")
                )
            )

            print(
                "Reranker score:",
                format_score(
                    source.get("reranker_score")
                )
            )

            print(
                "Reranker rank:",
                source.get("reranker_rank")
            )

            if DEBUG_MODE:

                print(
                    "Evidence:",
                    source["text"]
                )

    performance = result["performance"]

    retrieval = result.get(
        "retrieval_performance",
        {}
    )

    print("\n" + "-" * 65)
    print("PERFORMANCE")
    print("-" * 65)

    print(
        "Hybrid retrieval:",
        f"{retrieval.get('retrieval_seconds', 0):.4f}s"
    )

    print(
        "Reranking:",
        f"{retrieval.get('reranking_seconds', 0):.4f}s"
    )

    print(
        "Total retrieval:",
        f"{performance['retrieval_seconds']:.4f}s"
    )

    print(
        "Relevance guard:",
        f"{performance.get('guard_seconds', 0):.4f}s"
    )

    print(
        "Generation:",
        f"{performance['generation_seconds']:.4f}s"
    )

    print(
        "Total response time:",
        f"{performance['total_seconds']:.4f}s"
    )

    print(
        "Input tokens:",
        performance["input_tokens"]
    )

    print(
        "Output tokens:",
        performance["output_tokens"]
    )

    print(
        "Tokens per second:",
        f"{performance['tokens_per_second']:.2f}"
    )

    validation = result.get("validation")

    if validation:

        print("\nOUTPUT VALIDATION")

        print(
            "Valid:",
            validation["valid"]
        )

        print(
            "Repetition ratio:",
            f"{validation['repetition_ratio']:.2%}"
        )

        print(
            "Issues:",
            validation["issues"]
        )

    print("=" * 65)


def question_loop(pipeline):

    print("\nAdvanced RAG system ready.")

    print(
        "Ask a question about your document."
    )

    print(
        "Type exit or quit to stop."
    )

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

                print(
                    "Please enter a question."
                )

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
                f"\nError: {error}"
            )


def main():

    startup_start = time.perf_counter()

    print("=" * 65)
    print("INTELLIGENT DOCUMENT QUESTION ANSWERING")
    print("ADVANCED RAG SYSTEM")
    print("=" * 65)

    print("\nConfiguration:")

    print("Document:", PDF_PATH.name)

    print("Embedding model:", MODEL_NAME)

    print("LLM:", LLM_MODEL)

    print("Reranker:", RERANKER_MODEL)

    print("Candidate-K:", CANDIDATE_K)

    print("Final Top-K:", TOP_K)

    print(
        "Reranker threshold:",
        RERANKER_THRESHOLD
    )

    print(
        "Secondary guard:",
        USE_SECONDARY_GUARD
    )

    if not PDF_PATH.exists():

        raise FileNotFoundError(
            f"Document not found: {PDF_PATH}"
        )

    # STAGE 1: LLM connection

    print("\n[1/6] Checking LLM connection...")

    llm_client = LLMClient(
        model_name=LLM_MODEL,
        temperature=TEMPERATURE,
        context_window=CONTEXT_WINDOW,
        max_tokens=MAX_OUTPUT_TOKENS,
        repeat_penalty=REPEAT_PENALTY
    )

    llm_client.check_connection()

    print("LLM connection successful.")

    # STAGE 2: Embedding model

    print("\n[2/6] Loading embedding model...")

    embedding_engine = EmbeddingEngine(
        model_name=MODEL_NAME
    )

    # STAGE 3: FAISS cache

    print("\n[3/6] Loading document index...")

    vector_store = load_or_build_index(
        embedding_engine
    )

    # STAGE 4: Hybrid retrieval

    print("\n[4/6] Building hybrid retriever...")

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
        candidate_k=CANDIDATE_K,
        rrf_k=RRF_K,
        semantic_weight=SEMANTIC_WEIGHT,
        remove_stop_words=REMOVE_STOP_WORDS
    )

    # STAGE 5: Cross-encoder

    print("\n[5/6] Loading cross-encoder...")

    reranker = Reranker(
        model_name=RERANKER_MODEL,
        batch_size=4,
        max_length=512,
        device="cpu"
    )

    advanced_retriever = RerankedRetriever(
        retriever=hybrid,
        reranker=reranker,
        candidate_k=CANDIDATE_K
    )

    # STAGE 6: Advanced RAG pipeline

    print("\n[6/6] Initialising advanced RAG...")

    pipeline = AdvancedRAGPipeline(
        retriever=advanced_retriever,
        llm_client=llm_client,
        top_k=TOP_K,
        reranker_threshold=RERANKER_THRESHOLD,
        semantic_threshold=SEMANTIC_THRESHOLD,
        max_context_chars=MAX_CONTEXT_CHARS,
        max_retries=MAX_RETRIES,
        use_secondary_guard=USE_SECONDARY_GUARD
    )

    startup_time = (
        time.perf_counter() - startup_start
    )

    print("\nSYSTEM INITIALISED SUCCESSFULLY")

    print(
        f"Startup time: {startup_time:.4f}s"
    )

    question_loop(pipeline)


if __name__ == "__main__":

    main()
