
import time
import faiss
import requests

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

from llm_client import LLMClient
from rag_pipeline import RAGPipeline


# ==========================================
# FILE PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

PDF_PATH = BASE_DIR / "data" / "cv.pdf"

STORAGE_DIR = BASE_DIR / "storage"

MANIFEST_PATH = STORAGE_DIR / "manifest.json"

INDEX_PATH = STORAGE_DIR / "index.faiss"

METADATA_PATH = STORAGE_DIR / "metadata.json"


# ==========================================
# RETRIEVAL CONFIGURATION
# ==========================================

CHUNK_SIZE = 50

OVERLAP = 10

TOP_K = 3

SIMILARITY_THRESHOLD = 0.20

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

EMBEDDING_DIMENSION = 384

INDEX_TYPE = "FlatIP"


# ==========================================
# LLM CONFIGURATION
# ==========================================

LLM_MODEL = "qwen2.5:1.5b"

TEMPERATURE = 0.0

REPEAT_PENALTY = 1.2

CONTEXT_WINDOW = 2048

MAX_OUTPUT_TOKENS = 128

MAX_CONTEXT_CHARS = 4000

DEBUG_MODE = False


# ==========================================
# CACHE MANIFEST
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
# BUILD NEW INDEX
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


    print("\n[3/5] Generating embeddings...")

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    embeddings = embedding_engine.embed_documents(
        texts
    )

    dimension = embeddings.shape[1]

    print("Embedding shape:", embeddings.shape)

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

    MANIFEST_PATH.unlink(
        missing_ok=True
    )

    vector_store.save(
        str(STORAGE_DIR)
    )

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

    if valid:

        start = time.perf_counter()

        try:

            vector_store = VectorStore.load(
                str(STORAGE_DIR)
            )

            if vector_store.dimension != EMBEDDING_DIMENSION:

                raise ValueError(
                    "Saved embedding dimension mismatch."
                )

            if not isinstance(
                vector_store.index,
                faiss.IndexFlatIP
            ):

                raise ValueError(
                    "Unexpected FAISS index type."
                )

            if vector_store.count() == 0:

                raise ValueError(
                    "Saved index is empty."
                )

            if vector_store.count() != len(
                vector_store.metadata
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
                f"Index loading time: "
                f"{elapsed:.4f} seconds"
            )

            return vector_store

        except Exception as error:

            reasons.append(
                f"Index loading failed: {error}"
            )

    print("\nCACHE MISS")

    print("Reasons for rebuilding:")

    for reason in reasons:

        print("-", reason)

    return build_new_index(
        embedding_engine,
        current_manifest
    )


# ==========================================
# DISPLAY RAG RESPONSE
# ==========================================

def display_response(result):

    print("\n" + "=" * 60)

    print("ANSWER")

    print("=" * 60)

    print(result["answer"])

    print("\nStatus:", result["status"])

    if result["reason"]:

        print("Reason:", result["reason"])

    similarity = result["top_similarity"]

    if similarity is not None:

        print(
            "Top similarity:",
            round(similarity, 4)
        )

    print(
        "LLM called:",
        result["llm_called"]
    )


    # DISPLAY RETRIEVED EVIDENCE

    if result["sources"]:

        print("\nRETRIEVED SOURCES")

        print("-" * 60)

        for source in result["sources"]:

            print(
                f"\n[Source {source['source_id']}]"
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

            if source["similarity"] is not None:

                print(
                    "Similarity:",
                    round(
                        source["similarity"],
                        4
                    )
                )

            if DEBUG_MODE:

                print(
                    "Evidence:",
                    source["text"]
                )


    # DISPLAY PERFORMANCE

    performance = result["performance"]

    print("\nPERFORMANCE")

    print("-" * 60)

    print(
        f"Retrieval latency: "
        f"{performance['retrieval_seconds']:.4f} s"
    )

    print(
        f"LLM request latency: "
        f"{performance['generation_seconds']:.4f} s"
    )

    print(
        f"Total latency: "
        f"{performance['total_seconds']:.4f} s"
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
        f"Generation speed: "
        f"{performance['tokens_per_second']:.2f} tokens/sec"
    )

    if performance.get("done_reason") == "length":

        print(
            "Warning: Output may have reached "
            "the token limit."
        )

    print("=" * 60)


# ==========================================
# INTERACTIVE QUESTION LOOP
# ==========================================

def question_loop(pipeline):

    print("\nRAG SYSTEM READY!")

    print("Ask questions about your document.")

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

        try:

            print("\nProcessing question...")

            result = pipeline.answer(
                question
            )

            display_response(result)

        except requests.exceptions.ConnectionError:

            print(
                "\nCould not connect to Ollama."
            )

            print(
                "Make sure Ollama is running."
            )

        except requests.exceptions.Timeout:

            print(
                "\nThe LLM request timed out."
            )

        except requests.exceptions.RequestException as error:

            print(
                "\nLLM request failed:",
                error
            )

        except ValueError as error:

            print(
                "\nValidation error:",
                error
            )

        except RuntimeError as error:

            print(
                "\nProcessing error:",
                error
            )


# ==========================================
# MAIN APPLICATION
# ==========================================

def main():

    startup_start = time.perf_counter()

    print("=" * 60)

    print("INTELLIGENT DOCUMENT QA SYSTEM")

    print("LOCAL RETRIEVAL-AUGMENTED GENERATION")

    print("=" * 60)

    print("\nConfiguration:")

    print("Document:", PDF_PATH.name)

    print("Chunk size:", CHUNK_SIZE)

    print("Overlap:", OVERLAP)

    print("Top-K:", TOP_K)

    print(
        "Similarity threshold:",
        SIMILARITY_THRESHOLD
    )

    print("Embedding model:", MODEL_NAME)

    print("LLM:", LLM_MODEL)

    print("Temperature:", TEMPERATURE)

    print("Repeat penalty:", REPEAT_PENALTY)

    print("Context window:", CONTEXT_WINDOW)

    if not PDF_PATH.is_file():

        print(
            "\nDocument not found:",
            PDF_PATH
        )

        return

    try:

        print("\n[1/5] Initialising LLM client...")

        llm_client = LLMClient(
            model_name=LLM_MODEL,
            temperature=TEMPERATURE,
            context_window=CONTEXT_WINDOW,
            max_tokens=MAX_OUTPUT_TOKENS,
            repeat_penalty=REPEAT_PENALTY
        )

        llm_client.check_connection()

        print("Ollama connection successful.")


        print("\n[2/5] Initialising embedding engine...")

        embedding_engine = EmbeddingEngine(
            model_name=MODEL_NAME
        )


        print("\n[3/5] Loading document index...")

        vector_store = load_or_build_index(
            embedding_engine
        )


        print("\n[4/5] Initialising retriever...")

        retriever = Retriever(
            embedding_engine,
            vector_store
        )


        print("\n[5/5] Initialising RAG pipeline...")

        pipeline = RAGPipeline(
            retriever=retriever,
            llm_client=llm_client,
            top_k=TOP_K,
            similarity_threshold=SIMILARITY_THRESHOLD,
            max_context_chars=MAX_CONTEXT_CHARS
        )

        startup_time = (
            time.perf_counter() - startup_start
        )

        print(
            f"\nTotal startup time: "
            f"{startup_time:.4f} seconds"
        )

        question_loop(pipeline)

    except KeyboardInterrupt:

        print(
            "\nApplication stopped by user."
        )

    except Exception as error:

        print(
            "\nApplication error:",
            error
        )

        raise


if __name__ == "__main__":

    main()
