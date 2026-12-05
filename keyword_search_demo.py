
import json
import time

from pathlib import Path

from keyword_retriever import KeywordRetriever


BASE_DIR = Path(__file__).resolve().parent

METADATA_PATH = (
    BASE_DIR
    / "storage"
    / "metadata.json"
)

TOP_K = 3


# ==========================================
# LOAD EXISTING DOCUMENT CHUNKS
# ==========================================

def load_chunks():

    if not METADATA_PATH.is_file():

        raise FileNotFoundError(
            "Metadata file not found. "
            "Run main.py to build the document index."
        )

    with open(
        METADATA_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        chunks = json.load(file)

    if not isinstance(chunks, list):

        raise ValueError(
            "Expected a list of document chunks."
        )

    if not chunks:

        raise ValueError(
            "Metadata contains no document chunks."
        )

    return chunks


# ==========================================
# DISPLAY SEARCH RESULTS
# ==========================================

def display_results(results, latency):

    print("\n" + "=" * 60)

    print("BM25 SEARCH RESULTS")

    print("=" * 60)

    if not results:

        print("No matching keywords found.")

    for result in results:

        print(
            "\nRank:",
            result["keyword_rank"]
        )

        print(
            "Chunk:",
            result["chunk_id"]
        )

        print(
            "Document:",
            result["source"]
        )

        print(
            "Page:",
            result["page_number"]
        )

        print(
            "BM25 score:",
            round(result["bm25_score"], 4)
        )

        print(
            "Matched terms:",
            ", ".join(result["matched_terms"])
        )

        print("\nContent:")

        print(result["text"])

        print("-" * 60)

    print(
        f"\nRetrieval latency: "
        f"{latency * 1000:.4f} ms"
    )

    print("=" * 60)


# ==========================================
# MAIN
# ==========================================

def main():

    print("=" * 60)

    print("BM25 KEYWORD RETRIEVAL SYSTEM")

    print("=" * 60)

    start = time.perf_counter()

    chunks = load_chunks()

    print(
        "\nLoaded document chunks:",
        len(chunks)
    )

    build_start = time.perf_counter()

    retriever = KeywordRetriever(
        chunks,
        k1=1.5,
        b=0.75
    )

    build_time = (
        time.perf_counter() - build_start
    )

    startup_time = (
        time.perf_counter() - start
    )

    print(
        "Indexed chunks:",
        retriever.count()
    )

    print(
        f"BM25 build time: "
        f"{build_time * 1000:.4f} ms"
    )

    print(
        f"Total startup time: "
        f"{startup_time * 1000:.4f} ms"
    )

    print("\nKEYWORD SEARCH READY!")

    print("Type 'exit' or 'quit' to close.")

    while True:

        question = input(
            "\nEnter search query: "
        ).strip()

        if question.lower() in {
            "exit",
            "quit"
        }:

            print("\nGoodbye!")

            break

        if not question:

            print(
                "Please enter a valid query."
            )

            continue

        retrieval_start = (
            time.perf_counter()
        )

        results = retriever.retrieve(
            question,
            top_k=TOP_K
        )

        latency = (
            time.perf_counter()
            - retrieval_start
        )

        display_results(
            results,
            latency
        )


if __name__ == "__main__":

    main()
