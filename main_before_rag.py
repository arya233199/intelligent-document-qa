
import time
import faiss

from pathlib import Path

from pdf_loader import extract_pdf_text
from chunker import chunk_documents
from embeddings import EmbeddingEngine
from vector_store import VectorStore
from retriever import Retriever

from cache_manager import (
    create_manifest,
    save_manifest,
    load_manifest,
    validate_cache
)


# ==========================================
# APPLICATION CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

PDF_PATH = BASE_DIR / "data" / "cv.pdf"

STORAGE_DIR = BASE_DIR / "storage"

MANIFEST_PATH = STORAGE_DIR / "manifest.json"

INDEX_PATH = STORAGE_DIR / "index.faiss"

METADATA_PATH = STORAGE_DIR / "metadata.json"

CHUNK_SIZE = 50

OVERLAP = 10

TOP_K = 10

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

EMBEDDING_DIMENSION = 384

INDEX_TYPE = "FlatIP"


# ==========================================
# CREATE CURRENT MANIFEST
# ==========================================

def get_current_manifest():

    return create_manifest(
        pdf_path=PDF_PATH,
        chunk_size=CHUNK_SIZE,
        overlap=OVERLAP,
        model_name=MODEL_NAME,
        embedding_dimension=EMBEDDING_DIMENSION,
        index_type=INDEX_TYPE,
        normalised=True
    )


# ==========================================
# CHECK SAVED FILES
# ==========================================

def check_saved_files():

    missing_files = []

    for file_path in [
        INDEX_PATH,
        METADATA_PATH,
        MANIFEST_PATH
    ]:

        if not file_path.is_file():

            missing_files.append(
                file_path.name
            )

    return missing_files


# ==========================================
# BUILD NEW VECTOR INDEX
# ==========================================

def build_new_index(
    embedding_engine,
    current_manifest
):

    start = time.perf_counter()

    print("\n[1/5] Extracting PDF text...")

    pages = extract_pdf_text(
        str(PDF_PATH)
    )

    print("Total pages:", len(pages))


    print("\n[2/5] Creating document chunks...")

    chunks = chunk_documents(
        pages,
        chunk_size=CHUNK_SIZE,
        overlap=OVERLAP
    )

    print("Total chunks:", len(chunks))

    if not chunks:

        raise ValueError(
            "No document chunks were created."
        )


    print("\n[3/5] Generating document embeddings...")

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    embeddings = embedding_engine.embed_documents(
        texts
    )

    print(
        "Embedding shape:",
        embeddings.shape
    )

    dimension = embeddings.shape[1]

    if dimension != EMBEDDING_DIMENSION:

        raise ValueError(
            "Unexpected embedding dimension."
        )


    print("\n[4/5] Building FAISS index...")

    vector_store = VectorStore(
        dimension=dimension
    )

    vector_store.add(
        embeddings,
        chunks
    )

    print(
        "Total indexed vectors:",
        vector_store.count()
    )


    print("\n[5/5] Saving index and manifest...")

    STORAGE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Remove old manifest before overwriting
    # index files to prevent stale cache reuse.

    MANIFEST_PATH.unlink(
        missing_ok=True
    )

    vector_store.save(
        str(STORAGE_DIR)
    )

    # Ensure the document did not change
    # while we were processing it.

    latest_manifest = get_current_manifest()

    valid, reasons = validate_cache(
        current_manifest,
        latest_manifest
    )

    if not valid:

        raise RuntimeError(
            "Document or configuration changed "
            "during indexing. Restart the application."
        )

    save_manifest(
        current_manifest,
        MANIFEST_PATH
    )

    elapsed = time.perf_counter() - start

    print("\nIndex built successfully!")

    print(
        f"Index build time: {elapsed:.4f} seconds"
    )

    return vector_store


# ==========================================
# LOAD OR REBUILD INDEX
# ==========================================

def load_or_build_index(embedding_engine):

    print("\nChecking index cache...")

    current_manifest = get_current_manifest()

    saved_manifest = load_manifest(
        MANIFEST_PATH
    )

    valid, reasons = validate_cache(
        saved_manifest,
        current_manifest
    )

    missing_files = check_saved_files()

    for filename in missing_files:

        reasons.append(
            f"Missing file: {filename}"
        )

    if missing_files:

        valid = False


    # Attempt to load a valid saved index

    if valid:

        print("\nCache configuration matches.")

        print("Attempting to load saved index...")

        start = time.perf_counter()

        try:

            vector_store = VectorStore.load(
                str(STORAGE_DIR)
            )

            # Validate embedding dimension

            if (
                vector_store.dimension
                != EMBEDDING_DIMENSION
            ):

                raise ValueError(
                    "Saved embedding dimension mismatch."
                )

            # Validate index type

            if not isinstance(
                vector_store.index,
                faiss.IndexFlatIP
            ):

                raise ValueError(
                    "Unexpected FAISS index type."
                )

            # Validate vector count

            if vector_store.count() == 0:

                raise ValueError(
                    "Saved index is empty."
                )

            # Validate metadata count

            if (
                vector_store.count()
                != len(vector_store.metadata)
            ):

                raise ValueError(
                    "Vector and metadata count mismatch."
                )

            elapsed = time.perf_counter() - start

            print("\nCACHE HIT")

            print("Saved index loaded successfully.")

            print(
                "Total indexed vectors:",
                vector_store.count()
            )

            print(
                f"Index loading time: {elapsed:.4f} seconds"
            )

            return vector_store

        except Exception as error:

            reasons.append(
                f"Index loading failed: {error}"
            )


    # Rebuild if cache is missing or invalid

    print("\nCACHE MISS")

    print("Reasons for rebuilding:")

    for reason in reasons:

        print("-", reason)

    return build_new_index(
        embedding_engine,
        current_manifest
    )


# ==========================================
# QUESTION ANSWERING LOOP
# ==========================================

def question_loop(retriever):

    print("\nSystem ready!")

    print("Type 'exit' to quit.")

    print("=" * 60)

    while True:

        question = input(
            "\nAsk a question: "
        ).strip()

        if question.lower() == "exit":

            print("\nGoodbye!")

            break

        if not question:

            print(
                "Please enter a valid question."
            )

            continue

        start = time.perf_counter()

        results = retriever.retrieve(
            question,
            top_k=TOP_K
        )

        elapsed = time.perf_counter() - start

        print(
            "\nTotal retrieved chunks:",
            len(results)
        )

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

        print(
            f"\nRetrieval time: {elapsed:.4f} seconds"
        )


# ==========================================
# MAIN APPLICATION
# ==========================================

def main():

    startup_start = time.perf_counter()

    print("=" * 60)

    print("INTELLIGENT DOCUMENT QA SYSTEM")

    print("=" * 60)

    print("\nConfiguration:")

    print("Document:", PDF_PATH.name)

    print("Chunk size:", CHUNK_SIZE)

    print("Overlap:", OVERLAP)

    print("Top-K:", TOP_K)

    print("Embedding model:", MODEL_NAME)

    print("Embedding dimension:", EMBEDDING_DIMENSION)


    if not PDF_PATH.is_file():

        print(
            "\nDocument not found:",
            PDF_PATH
        )

        return


    try:

        print("\nInitialising embedding engine...")

        embedding_engine = EmbeddingEngine(
            model_name=MODEL_NAME
        )

        vector_store = load_or_build_index(
            embedding_engine
        )

        print("\nInitialising retriever...")

        retriever = Retriever(
            embedding_engine,
            vector_store
        )

        startup_time = (
            time.perf_counter() - startup_start
        )

        print(
            f"\nTotal startup time: {startup_time:.4f} seconds"
        )

        question_loop(retriever)

    except KeyboardInterrupt:

        print("\nApplication stopped by user.")

    except Exception as error:

        print(
            "\nApplication error:",
            error
        )

        raise


if __name__ == "__main__":

    main()
