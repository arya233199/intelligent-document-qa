
import json
import time
import statistics

from datetime import datetime
from pathlib import Path

from main import (
    MODEL_NAME,
    load_or_build_index
)

from embeddings import EmbeddingEngine
from retriever import Retriever
from keyword_retriever import KeywordRetriever
from query_preprocessor import QueryPreprocessor


BASE_DIR = Path(__file__).resolve().parent

REPORT_DIR = BASE_DIR / "evaluation_results"

K_VALUES = [1, 3, 5, 10]

WARMUP_RUNS = 2

REPETITIONS = 5


# ==========================================
# EVALUATION DATASET
# ==========================================

DATASET = [
    {
        "id": 1,
        "question": "Python Java JavaScript SQL",
        "relevant_chunks": [
            "cv.pdf_p1_c2"
        ]
    },
    {
        "id": 2,
        "question": "PostgreSQL pgvector",
        "relevant_chunks": [
            "cv.pdf_p1_c9",
            "cv.pdf_p1_c10"
        ]
    },
    {
        "id": 3,
        "question": "93.12%",
        "relevant_chunks": [
            "cv.pdf_p1_c11"
        ]
    },
    {
        "id": 4,
        "question": "Tristha Global",
        "relevant_chunks": [
            "cv.pdf_p1_c6"
        ]
    },
    {
        "id": 5,
        "question": (
            "What is the candidate's highest "
            "educational qualification?"
        ),
        "relevant_chunks": [
            "cv.pdf_p1_c1",
            "cv.pdf_p1_c12"
        ]
    },
    {
        "id": 6,
        "question": (
            "What accuracy did the multimodal "
            "satellite classification model achieve?"
        ),
        "relevant_chunks": [
            "cv.pdf_p1_c11"
        ]
    },
    {
        "id": 7,
        "question": (
            "Which university did the candidate "
            "attend for their master's degree?"
        ),
        "relevant_chunks": [
            "cv.pdf_p1_c12"
        ]
    },
    {
        "id": 8,
        "question": "astronaut",
        "relevant_chunks": []
    },
    {
        "id": 9,
        "question": (
            "Which medical school did "
            "the candidate attend?"
        ),
        "relevant_chunks": []
    },
    {
        "id": 10,
        "question": (
            "Where did the candidate work "
            "as a commercial airline pilot?"
        ),
        "relevant_chunks": []
    },
    {
        "id": 11,
        "question": (
            "What experience does the "
            "candidate have in Italian cooking?"
        ),
        "relevant_chunks": []
    }
]


# ==========================================
# RETRIEVAL METRICS
# ==========================================

def calculate_metrics(
    retrieved_ids,
    relevant_ids,
    k
):

    retrieved_ids = retrieved_ids[:k]

    relevant_set = set(relevant_ids)

    retrieved_set = set(retrieved_ids)

    hits = len(
        retrieved_set & relevant_set
    )

    precision = hits / k

    recall = (
        hits / len(relevant_set)
        if relevant_set
        else 0.0
    )

    reciprocal_rank = 0.0

    for rank, chunk_id in enumerate(
        retrieved_ids,
        start=1
    ):

        if chunk_id in relevant_set:

            reciprocal_rank = 1 / rank

            break

    return {
        "precision": precision,
        "recall": recall,
        "reciprocal_rank": reciprocal_rank,
        "hit_rate": float(hits > 0)
    }


# ==========================================
# FILTERED BM25 ADAPTER
# ==========================================

class FilteredKeywordRetriever:

    def __init__(self, keyword_retriever):

        self.keyword_retriever = (
            keyword_retriever
        )

        self.preprocessor = (
            QueryPreprocessor(
                remove_stop_words=True
            )
        )


    def retrieve(
        self,
        question,
        top_k=3
    ):

        processed = self.preprocessor.process(
            question
        )

        query = processed["processed_query"]

        if not query:

            return []

        return self.keyword_retriever.retrieve(
            query,
            top_k=top_k
        )


# ==========================================
# VALIDATE GROUND TRUTH
# ==========================================

def validate_dataset(chunks):

    available_ids = {
        chunk["chunk_id"]
        for chunk in chunks
    }

    for item in DATASET:

        for chunk_id in item["relevant_chunks"]:

            if chunk_id not in available_ids:

                raise ValueError(
                    f"Unknown ground-truth chunk: "
                    f"{chunk_id}"
                )


# ==========================================
# EVALUATE ONE RETRIEVER
# ==========================================

def evaluate_retriever(
    name,
    retriever
):

    print("\n" + "=" * 70)
    print("EVALUATING:", name)
    print("=" * 70)

    max_k = max(K_VALUES)

    # Warm up the retrieval engine

    for _ in range(WARMUP_RUNS):

        retriever.retrieve(
            DATASET[0]["question"],
            top_k=max_k
        )

    records = []

    all_latencies = []

    for item in DATASET:

        question = item["question"]

        relevant_ids = item["relevant_chunks"]

        latencies = []

        results = []

        # Repeat each query for latency measurement

        for _ in range(REPETITIONS):

            start = time.perf_counter()

            results = retriever.retrieve(
                question,
                top_k=max_k
            )

            elapsed_ms = (
                time.perf_counter() - start
            ) * 1000

            latencies.append(elapsed_ms)

            all_latencies.append(elapsed_ms)

        retrieved_ids = [
            result["chunk_id"]
            for result in results
        ]

        answerable = bool(relevant_ids)

        metrics = {}

        if answerable:

            for k in K_VALUES:

                metrics[str(k)] = (
                    calculate_metrics(
                        retrieved_ids,
                        relevant_ids,
                        k
                    )
                )

        ranked_results = []

        for rank, result in enumerate(
            results,
            start=1
        ):

            
            ranked_results.append({
                "rank": rank,
                "chunk_id": result["chunk_id"],
                "similarity": (
                    float(result["similarity"])
                    if result.get("similarity") is not None
                    else None
                ),
                "bm25_score": (
                    float(result["bm25_score"])
                    if result.get("bm25_score") is not None
                    else None
                ),
                "rrf_score": (
                    float(result["rrf_score"])
                    if result.get("rrf_score") is not None
                    else None
                ),
                "semantic_rank": result.get(
                    "semantic_rank"
                ),
                "keyword_rank": result.get(
                    "keyword_rank"
                ),
                "matched_terms": result.get(
                    "matched_terms", []
                )
            })

        mean_latency = statistics.mean(
            latencies
        )

        record = {
            "id": item["id"],
            "question": question,
            "answerable": answerable,
            "relevant_chunks": relevant_ids,
            "retrieved_chunks": retrieved_ids,
            "ranked_results": ranked_results,
            "metrics": metrics,
            "mean_latency_ms": mean_latency,
            "latency_samples_ms": latencies
        }

        records.append(record)

        print("\nQuestion:", question)

        print(
            "Answerable:",
            answerable
        )

        print(
            "Expected:",
            relevant_ids
        )

        print(
            "Top 3 retrieved:",
            retrieved_ids[:3]
        )

        print(
            f"Mean latency: "
            f"{mean_latency:.4f} ms"
        )

        if answerable:

            print(
                "Hit@3:",
                metrics["3"]["hit_rate"]
            )

        else:

            print(
                "Returned candidates:",
                len(retrieved_ids)
            )

        print("-" * 70)


    # ======================================
    # AGGREGATE ANSWERABLE QUESTION METRICS
    # ======================================

    answerable_records = [
        record
        for record in records
        if record["answerable"]
    ]

    unsupported_records = [
        record
        for record in records
        if not record["answerable"]
    ]

    summary = {}

    for k in K_VALUES:

        key = str(k)

        summary[key] = {
            "precision": statistics.mean([
                r["metrics"][key]["precision"]
                for r in answerable_records
            ]),
            "recall": statistics.mean([
                r["metrics"][key]["recall"]
                for r in answerable_records
            ]),
            "mrr": statistics.mean([
                r["metrics"][key]["reciprocal_rank"]
                for r in answerable_records
            ]),
            "hit_rate": statistics.mean([
                r["metrics"][key]["hit_rate"]
                for r in answerable_records
            ])
        }

    unsupported_with_results = sum(
        bool(record["retrieved_chunks"])
        for record in unsupported_records
    )

    return {
        "name": name,
        "metrics": summary,
        "mean_latency_ms": statistics.mean(
            all_latencies
        ),
        "median_latency_ms": statistics.median(
            all_latencies
        ),
        "latency_samples": len(all_latencies),
        "unsupported_queries": len(
            unsupported_records
        ),
        "unsupported_with_results": (
            unsupported_with_results
        ),
        "records": records
    }


# ==========================================
# DISPLAY COMPARISON
# ==========================================

def print_comparison(results):

    print("\n" + "=" * 85)
    print("FINAL RETRIEVAL COMPARISON")
    print("=" * 85)

    for k in K_VALUES:

        print(f"\nTOP-K = {k}")

        print(
            f"{'Method':<22}"
            f"{'Precision':>12}"
            f"{'Recall':>12}"
            f"{'MRR':>12}"
            f"{'Hit Rate':>12}"
        )

        print("-" * 70)

        for result in results:

            metrics = result["metrics"][str(k)]

            print(
                f"{result['name']:<22}"
                f"{metrics['precision']:>12.4f}"
                f"{metrics['recall']:>12.4f}"
                f"{metrics['mrr']:>12.4f}"
                f"{metrics['hit_rate']:>12.4f}"
            )

    print("\nLATENCY COMPARISON")

    print("-" * 70)

    for result in results:

        print(
            f"{result['name']:<22}"
            f"Mean: "
            f"{result['mean_latency_ms']:>9.4f} ms"
            f"  Median: "
            f"{result['median_latency_ms']:>9.4f} ms"
        )

    print("\nUNSUPPORTED QUERY CANDIDATES")

    print("-" * 70)

    for result in results:

        print(
            f"{result['name']:<22}"
            f"{result['unsupported_with_results']}"
            f"/{result['unsupported_queries']}"
            f" returned candidates"
        )

    print(
        "\nNote: Returning a candidate does not "
        "mean a question is answerable."
    )

    print(
        "No generation or similarity guardrail "
        "was applied in this comparison."
    )


# ==========================================
# SAVE JSON REPORT
# ==========================================

def save_report(results):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    report_path = (
        REPORT_DIR
        / f"retrieval_comparison_{timestamp}.json"
    )

    report = {
        "timestamp": timestamp,
        "dataset_size": len(DATASET),
        "k_values": K_VALUES,
        "repetitions": REPETITIONS,
        "warmup_runs": WARMUP_RUNS,
        "results": results
    }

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

    print("\nReport saved to:")

    print(report_path)


# ==========================================
# MAIN
# ==========================================

def main():

    print("=" * 70)
    print("SEMANTIC VS KEYWORD RETRIEVAL EVALUATION")
    print("=" * 70)

    print("\nEvaluation questions:", len(DATASET))

    print(
        "Answerable questions:",
        sum(
            bool(item["relevant_chunks"])
            for item in DATASET
        )
    )

    print(
        "Unsupported questions:",
        sum(
            not item["relevant_chunks"]
            for item in DATASET
        )
    )

    print("\n[1/4] Loading embedding model...")

    embedding_engine = EmbeddingEngine(
        model_name=MODEL_NAME
    )

    print("\n[2/4] Loading document index...")

    vector_store = load_or_build_index(
        embedding_engine
    )

    chunks = vector_store.metadata

    validate_dataset(chunks)

    print(
        "Available chunks:",
        len(chunks)
    )

    print("\n[3/4] Initialising retrievers...")

    semantic_retriever = Retriever(
        embedding_engine,
        vector_store
    )

    keyword_retriever = KeywordRetriever(
        chunks,
        k1=1.5,
        b=0.75
    )

    filtered_retriever = (
        FilteredKeywordRetriever(
            keyword_retriever
        )
    )

    configurations = [
        (
            "Semantic",
            semantic_retriever
        ),
        (
            "BM25",
            keyword_retriever
        ),
        (
            "BM25 Filtered",
            filtered_retriever
        )
    ]

    print("\n[4/4] Running evaluation...")

    results = []

    for name, retriever in configurations:

        result = evaluate_retriever(
            name,
            retriever
        )

        results.append(result)

    print_comparison(results)

    save_report(results)

    print("\nEVALUATION COMPLETE!")


if __name__ == "__main__":

    main()
