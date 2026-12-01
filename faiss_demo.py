
import faiss
import numpy as np


# Step 1: Create sample document vectors

vectors = np.array([
    [1.0, 0.0],
    [0.6, 0.8],
    [0.0, 1.0],
    [-1.0, 0.0]
], dtype=np.float32)


# Step 2: Define the vector dimension

dimension = vectors.shape[1]


# Step 3: Create a FAISS index

index = faiss.IndexFlatIP(dimension)


# Step 4: Add vectors to the index

index.add(vectors)

print("Vector dimension:", dimension)
print("Total vectors:", index.ntotal)


# Step 5: Create a query vector

query = np.array([
    [0.0, 1.0]
], dtype=np.float32)


# Step 6: Search for the top 3 vectors

scores, indices = index.search(query, 3)


# Step 7: Display the results

print("Similarity scores:", scores)
print("Vector indices:", indices)


for rank, vector_id in enumerate(indices[0], start=1):

    print("\nRank:", rank)
    print("Vector ID:", vector_id)
    print("Vector:", vectors[vector_id])
    print("Similarity:", scores[0][rank - 1])
