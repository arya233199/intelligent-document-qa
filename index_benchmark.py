
import faiss
import numpy as np
import time


# ---------------------------------------
# 1. Configuration
# ---------------------------------------

DIMENSION = 384
NUM_VECTORS = 50_000
NUM_QUERIES = 100
TOP_K = 5
NLIST = 100

rng = np.random.default_rng(42)

faiss.omp_set_num_threads(4)


# ---------------------------------------
# 2. Generate random document vectors
# ---------------------------------------

print("Generating document vectors...")

vectors = rng.random(
    (NUM_VECTORS, DIMENSION),
    dtype=np.float32
)

faiss.normalize_L2(vectors)

print("Document shape:", vectors.shape)


# ---------------------------------------
# 3. Generate query vectors
# ---------------------------------------

queries = rng.random(
    (NUM_QUERIES, DIMENSION),
    dtype=np.float32
)

faiss.normalize_L2(queries)

print("Query shape:", queries.shape)


# ---------------------------------------
# 4. Create exact search index
# ---------------------------------------

print("\nBuilding Flat index...")

start = time.perf_counter()

flat_index = faiss.IndexFlatIP(DIMENSION)
flat_index.add(vectors)

flat_build_time = time.perf_counter() - start


# ---------------------------------------
# 5. Create IVF index
# ---------------------------------------

print("Building IVF index...")

start = time.perf_counter()

quantizer = faiss.IndexFlatIP(DIMENSION)

ivf_index = faiss.IndexIVFFlat(
    quantizer,
    DIMENSION,
    NLIST,
    faiss.METRIC_INNER_PRODUCT
)

ivf_index.train(vectors)
ivf_index.add(vectors)

ivf_index.nprobe = 20

ivf_build_time = time.perf_counter() - start


# ---------------------------------------
# 6. Create HNSW index
# ---------------------------------------

print("Building HNSW index...")

start = time.perf_counter()

hnsw_index = faiss.IndexHNSWFlat(
    DIMENSION,
    32,
    faiss.METRIC_INNER_PRODUCT
)

hnsw_index.hnsw.efConstruction = 100
hnsw_index.hnsw.efSearch = 64

hnsw_index.add(vectors)

hnsw_build_time = time.perf_counter() - start


# ---------------------------------------
# 7. Benchmark search latency
# ---------------------------------------

def benchmark(index, queries, top_k):

    # Warm-up search
    index.search(queries[:1], top_k)

    start = time.perf_counter()

    scores, indices = index.search(
        queries,
        top_k
    )

    elapsed = time.perf_counter() - start

    avg_time_ms = (
        elapsed / len(queries)
    ) * 1000

    return scores, indices, avg_time_ms


# ---------------------------------------
# 8. Calculate recall
# ---------------------------------------

def calculate_recall(
    exact_indices,
    approximate_indices
):

    total_recall = 0

    for exact, approximate in zip(
        exact_indices,
        approximate_indices
    ):

        exact_set = set(exact)
        approximate_set = set(approximate)

        matches = len(
            exact_set & approximate_set
        )

        total_recall += matches / len(exact)

    return total_recall / len(exact_indices)


# ---------------------------------------
# 9. Run benchmarks
# ---------------------------------------

print("\nRunning search benchmarks...")

_, flat_ids, flat_time = benchmark(
    flat_index, queries, TOP_K
)

_, ivf_ids, ivf_time = benchmark(
    ivf_index, queries, TOP_K
)

_, hnsw_ids, hnsw_time = benchmark(
    hnsw_index, queries, TOP_K
)


# ---------------------------------------
# 10. Calculate approximate recall
# ---------------------------------------

ivf_recall = calculate_recall(
    flat_ids, ivf_ids
)

hnsw_recall = calculate_recall(
    flat_ids, hnsw_ids
)


# ---------------------------------------
# 11. Print results
# ---------------------------------------

print("\n" + "=" * 65)
print("VECTOR SEARCH BENCHMARK")
print("=" * 65)

print(f"Total vectors: {NUM_VECTORS:,}")
print(f"Dimensions: {DIMENSION}")
print(f"Queries: {NUM_QUERIES}")
print(f"Top K: {TOP_K}")

print("-" * 65)

print(
    f"{'Index':<12}"
    f"{'Build (s)':>12}"
    f"{'Search (ms)':>15}"
    f"{'Recall':>12}"
)

print("-" * 65)

results = [
    ("Flat", flat_build_time, flat_time, 1.0),
    ("IVF", ivf_build_time, ivf_time, ivf_recall),
    ("HNSW", hnsw_build_time, hnsw_time, hnsw_recall)
]

for name, build, search, recall in results:

    print(
        f"{name:<12}"
        f"{build:>12.3f}"
        f"{search:>15.4f}"
        f"{recall:>11.2%}"
    )

print("=" * 65)
