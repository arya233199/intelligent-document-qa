
from collections import defaultdict


semantic_results = [
    "c4",
    "c13",
    "c10"
]

keyword_results = [
    "c2",
    "c4",
    "c7"
]

RRF_K = 60

scores = defaultdict(float)


print("=" * 60)
print("RECIPROCAL RANK FUSION DEMO")
print("=" * 60)


# ======================================
# SEMANTIC CONTRIBUTIONS
# ======================================

print("\nSEMANTIC CONTRIBUTIONS")

for rank, chunk_id in enumerate(
    semantic_results,
    start=1
):

    contribution = 1 / (RRF_K + rank)

    scores[chunk_id] += contribution

    print(
        f"{chunk_id} | "
        f"Rank: {rank} | "
        f"Contribution: {contribution:.6f}"
    )


# ======================================
# KEYWORD CONTRIBUTIONS
# ======================================

print("\nKEYWORD CONTRIBUTIONS")

for rank, chunk_id in enumerate(
    keyword_results,
    start=1
):

    contribution = 1 / (RRF_K + rank)

    scores[chunk_id] += contribution

    print(
        f"{chunk_id} | "
        f"Rank: {rank} | "
        f"Contribution: {contribution:.6f}"
    )


# ======================================
# FINAL FUSED RANKING
# ======================================

ranked_results = sorted(
    scores.items(),
    key=lambda item: (-item[1], item[0])
)


print("\n" + "=" * 60)
print("FINAL FUSED RANKING")
print("=" * 60)

for rank, (chunk_id, score) in enumerate(
    ranked_results,
    start=1
):

    print(
        f"Rank {rank} | "
        f"Chunk: {chunk_id} | "
        f"RRF score: {score:.6f}"
    )
