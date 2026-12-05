
from rank_bm25 import BM25Okapi


documents = [
    "Python is used for machine learning and data science",
    "Java is used for enterprise software development",
    "Python supports data analysis and automation",
    "Docker and Kubernetes support container deployment",
    "PostgreSQL and pgvector support vector similarity search"
]


# ======================================
# TOKENISE DOCUMENTS
# ======================================

tokenised_documents = [
    document.lower().split()
    for document in documents
]


# ======================================
# BUILD BM25 INDEX
# ======================================

bm25 = BM25Okapi(
    tokenised_documents,
    k1=1.5,
    b=0.75
)


# ======================================
# SEARCH
# ======================================

query = "Python machine learning"

tokenised_query = query.lower().split()

scores = bm25.get_scores(
    tokenised_query
)


# ======================================
# RANK DOCUMENTS
# ======================================

ranked_indices = sorted(
    range(len(scores)),
    key=lambda index: scores[index],
    reverse=True
)


print("=" * 60)
print("BM25 KEYWORD SEARCH DEMO")
print("=" * 60)

print("\nQuery:", query)

print("\nTokenised query:", tokenised_query)

print("\nSEARCH RESULTS")


for rank, index in enumerate(
    ranked_indices,
    start=1
):

    print("\nRank:", rank)

    print("Document:", documents[index])

    print(
        "BM25 score:",
        round(float(scores[index]), 4)
    )

    print("-" * 60)
