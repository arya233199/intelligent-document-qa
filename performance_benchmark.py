
import time
import json
import statistics

import numpy as np

from datetime import datetime, timezone

from main import (
    BASE_DIR,
    MODEL_NAME,
    CHUNK_SIZE,
    OVERLAP,
    TOP_K,
    get_current_manifest,
    build_new_index,
    load_or_build_index
)

from embeddings import EmbeddingEngine
from retriever import Retriever


# ==========================================
# BENCHMARK CONFIGURATION
# ==========================================

WARMUP_RUNS = 3

REPETITIONS = 5

STARTUP_RUNS = 3

REPORT_DIR = BASE_DIR / "benchmark_results"

QUESTIONS = [
    "What is the candidate's highest educational qualification?",
    "What programming languages does the candidate know?",
    "Where did the candidate work as a test engineer?",
    "What experience does the candidate have with SQL?",
    "What was the satellite classification project?",
    "What machine learning frameworks does the candidate know?",
    "What cloud technologies does the candidate know?",
    "What certifications does the candidate have?",
    "What experience does the candidate have with RAG?",
    "What experience does the candidate have in cooking Italian food?"
]


# ==========================================
# CALCULATE PERFORMANCE STATISTICS
# ==========================================

def calculate_statistics(times):

    if not times:
        raise ValueError("No measurements available.")

    return {
        "samples": len(times),
        "mean_ms": round(statistics.mean(times), 4),
        "median_ms": round(statistics.median(times), 4),
        "p95_ms": round(float(np.percentile(times, 95)), 4),
        "p99_ms": round(float(np.percentile(times, 99)), 4),
        "min_ms": round(min(times), 4),
        "max_ms": round(max(times), 4),
        "std_dev_ms": round(statistics.pstdev(times), 4)
    }


# ==========================================
# PRINT PERFORMANCE STATISTICS
# ==========================================

def print_statistics(title, stats):

    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)

    for name, value in stats.items():

        print(f"{name:<20}: {value}")


# ==========================================
# BENCHMARK INDEX BUILDING AND LOADING
# ==========================================

def benchmark_index(embedding_engine):

    build_times = []
    load_times = []

    vector_store = None

    for run in range(STARTUP_RUNS):

        print(
            f"\nIndex benchmark run "
            f"{run + 1}/{STARTUP_RUNS}"
        )

        manifest = get_current_manifest()

        # Force a fresh index build

        start = time.perf_counter()

        vector_store = build_new_index(
            embedding_engine,
            manifest
        )

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        build_times.append(elapsed)

        # Load the saved index

        start = time.perf_counter()

        vector_store = load_or_build_index(
            embedding_engine
        )

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        load_times.append(elapsed)

    build_stats = calculate_statistics(
        build_times
    )

    load_stats = calculate_statistics(
        load_times
    )

    speedup = (
        statistics.mean(build_times)
        / statistics.mean(load_times)
    )

    reduction = (
        1 - statistics.mean(load_times)
        / statistics.mean(build_times)
    ) * 100

    print_statistics(
        "INDEX BUILD PERFORMANCE",
        build_stats
    )

    print_statistics(
        "INDEX LOAD PERFORMANCE",
        load_stats
    )

    print(f"\nIndex speedup: {speedup:.2f}x")

    print(
        f"Index time reduction: "
        f"{reduction:.2f}%"
    )

    return vector_store, {
        "build": build_stats,
        "load": load_stats,
        "speedup": round(speedup, 4),
        "reduction_percent": round(reduction, 4),
        "raw_build_times_ms": build_times,
        "raw_load_times_ms": load_times
    }


# ==========================================
# BENCHMARK QUERY RETRIEVAL
# ==========================================

def benchmark_retrieval(retriever):

    all_times = []

    question_results = []

    print("\nPerforming warm-up queries...")

    for i in range(WARMUP_RUNS):

        retriever.retrieve(
            QUESTIONS[i % len(QUESTIONS)],
            top_k=TOP_K
        )

    print("Warm-up completed.")

    print("\nStarting retrieval benchmark...")

    for question in QUESTIONS:

        question_times = []

        results = []

        for repetition in range(REPETITIONS):

            start = time.perf_counter()

            results = retriever.retrieve(
                question,
                top_k=TOP_K
            )

            elapsed = (
                time.perf_counter() - start
            ) * 1000

            question_times.append(elapsed)

            all_times.append(elapsed)

        stats = calculate_statistics(
            question_times
        )

        top_similarity = None

        top_chunk_id = None

        if results:

            top_similarity = float(
                results[0]["similarity"]
            )

            top_chunk_id = results[0]["chunk_id"]

        question_results.append({
            "question": question,
            "statistics": stats,
            "retrieved_chunks": len(results),
            "top_similarity": top_similarity,
            "top_chunk_id": top_chunk_id,
            "raw_times_ms": question_times
        })

        print("\nQuestion:", question)

        print(
            f"Mean latency: "
            f"{stats['mean_ms']:.4f} ms"
        )

        print(
            "Top similarity:",
            top_similarity
        )

        print(
            "Top chunk:",
            top_chunk_id
        )

    overall_stats = calculate_statistics(
        all_times
    )

    total_seconds = sum(all_times) / 1000

    throughput = (
        len(all_times) / total_seconds
    )

    print_statistics(
        "OVERALL RETRIEVAL PERFORMANCE",
        overall_stats
    )

    print(
        f"\nSequential throughput: "
        f"{throughput:.2f} queries/sec"
    )

    return {
        "overall": overall_stats,
        "throughput_qps": round(throughput, 4),
        "questions": question_results
    }


# ==========================================
# SAVE BENCHMARK REPORT
# ==========================================

def save_report(report):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S_%f")

    report_path = (
        REPORT_DIR
        / f"benchmark_{timestamp}.json"
    )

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

    print("\nBenchmark report saved:")

    print(report_path)


# ==========================================
# MAIN BENCHMARK APPLICATION
# ==========================================

def main():

    print("=" * 60)

    print("RAG PERFORMANCE BENCHMARK")

    print("=" * 60)

    print("Embedding model:", MODEL_NAME)

    print("Chunk size:", CHUNK_SIZE)

    print("Overlap:", OVERLAP)

    print("Top-K:", TOP_K)

    print("Questions:", len(QUESTIONS))

    print("Repetitions:", REPETITIONS)

    print("Warm-up runs:", WARMUP_RUNS)

    print("\nInitialising embedding model...")

    start = time.perf_counter()

    embedding_engine = EmbeddingEngine(
        model_name=MODEL_NAME
    )

    model_load_time = (
        time.perf_counter() - start
    ) * 1000

    print(
        f"Model loading time: "
        f"{model_load_time:.4f} ms"
    )

    vector_store, index_results = benchmark_index(
        embedding_engine
    )

    retriever = Retriever(
        embedding_engine,
        vector_store
    )

    retrieval_results = benchmark_retrieval(
        retriever
    )

    report = {
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "configuration": {
            "model": MODEL_NAME,
            "chunk_size": CHUNK_SIZE,
            "overlap": OVERLAP,
            "top_k": TOP_K,
            "warmup_runs": WARMUP_RUNS,
            "repetitions": REPETITIONS,
            "index_runs": STARTUP_RUNS,
            "total_vectors": vector_store.count()
        },
        "model_load_time_ms": model_load_time,
        "index_performance": index_results,
        "retrieval_performance": retrieval_results
    }

    save_report(report)

    print("\nBenchmark completed successfully!")


if __name__ == "__main__":

    main()
