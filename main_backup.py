
from pathlib import Path

from pdf_loader import extract_pdf_text
from chunker import chunk_documents
from embeddings import EmbeddingEngine
from vector_store import VectorStore
from retriever import Retriever


def main():

    print("=" * 60)
    print("INTELLIGENT DOCUMENT QA SYSTEM")
    print("=" * 60)

    # Configuration
    CHUNK_SIZE = 100
    OVERLAP = 20
    TOP_K = 3

    pdf_path = Path(__file__).resolve().parent / "data" / "cv.pdf"

    print("\nConfiguration:")
    print("Chunk size:", CHUNK_SIZE)
    print("Overlap:", OVERLAP)
    print("Top-K:", TOP_K)

    # ---------------------------------
    # STEP 1: Extract PDF text
    # ---------------------------------

    print("\n[1/5] Extracting PDF text...")

    pages = extract_pdf_text(str(pdf_path))

    print("Total pages:", len(pages))

    # ---------------------------------
    # STEP 2: Create document chunks
    # ---------------------------------

    print("\n[2/5] Creating document chunks...")

    chunks = chunk_documents(
        pages,
        chunk_size=CHUNK_SIZE,
        overlap=OVERLAP
    )

    print("Total chunks:", len(chunks))

    if not chunks:
        print("No document chunks found.")
        return

    # ---------------------------------
    # DEBUGGING: Inspect chunk sizes
    # ---------------------------------

    print("\n" + "=" * 60)
    print("CHUNK DEBUGGING INFORMATION")
    print("=" * 60)

    oversized_chunks = 0

    for chunk in chunks:

        word_count = len(chunk["text"].split())

        print(
            chunk["chunk_id"],
            "| Word count:",
            word_count
        )

        if word_count > CHUNK_SIZE:

            print("WARNING: Chunk exceeds configured size!")

            oversized_chunks += 1

    print("-" * 60)

    print("Oversized chunks:", oversized_chunks)

    if oversized_chunks == 0:

        print("PASS: All chunks are within the word limit.")

    else:

        print("FAIL: Chunk size configuration needs investigation.")

    print("=" * 60)

    # ---------------------------------
    # STEP 3: Generate embeddings
    # ---------------------------------

    print("\n[3/5] Generating embeddings...")

    embedding_engine = EmbeddingEngine()

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    document_embeddings = (
        embedding_engine.embed_documents(texts)
    )

    print(
        "Embedding shape:",
        document_embeddings.shape
    )

    # ---------------------------------
    # STEP 4: Build FAISS VectorStore
    # ---------------------------------

    print("\n[4/5] Building FAISS index...")

    dimension = document_embeddings.shape[1]

    vector_store = VectorStore(
        dimension=dimension
    )

    vector_store.add(
        document_embeddings,
        chunks
    )

    print(
        "Total indexed vectors:",
        vector_store.count()
    )

    # ---------------------------------
    # STEP 5: Initialise Retriever
    # ---------------------------------

    print("\n[5/5] Initialising retriever...")

    retriever = Retriever(
        embedding_engine,
        vector_store
    )

    print("\nSystem ready!")
    print("Type 'exit' to quit.")
    print("=" * 60)

    # ---------------------------------
    # Interactive question loop
    # ---------------------------------

    while True:

        question = input(
            "\nAsk a question: "
        ).strip()

        if question.lower() == "exit":

            print("\nGoodbye!")
            break

        if not question:

            print("Please enter a question.")
            continue

        results = retriever.retrieve(
            question,
            top_k=TOP_K
        )

        if not results:

            print("No results found.")
            continue

        print("\nTotal retrieved chunks:", len(results))

        for rank, result in enumerate(
            results,
            start=1
        ):

            print("\nRank:", rank)

            print(
                "Chunk ID:",
                result["chunk_id"]
            )

            print(
                "Source:",
                result["source"]
            )

            print(
                "Page:",
                result["page_number"]
            )

            print(
                "Word count:",
                len(result["text"].split())
            )

            print(
                "Similarity:",
                round(result["similarity"], 4)
            )

            print(
                "Text:",
                result["text"]
            )

            print("-" * 60)


if __name__ == "__main__":

    try:
        main()

    except FileNotFoundError as error:
        print("File error:", error)

    except ValueError as error:
        print("Value error:", error)

    except KeyboardInterrupt:
        print("\nProgram stopped by user.")
