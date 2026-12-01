
import faiss
import numpy as np
import json

from pathlib import Path


# ---------------------------------
# STEP 1: Define storage paths
# ---------------------------------

STORAGE_DIR = Path(__file__).resolve().parent / "demo_storage"

STORAGE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

INDEX_PATH = STORAGE_DIR / "index.faiss"

METADATA_PATH = STORAGE_DIR / "metadata.json"


# ---------------------------------
# STEP 2: Create sample vectors
# ---------------------------------

vectors = np.array([
    [1.0, 0.0],
    [0.6, 0.8],
    [0.0, 1.0]
], dtype=np.float32)


# ---------------------------------
# STEP 3: Create sample metadata
# ---------------------------------

metadata = [
    {
        "chunk_id": "chunk_1",
        "text": "Python programming",
        "source": "demo.pdf",
        "page_number": 1
    },
    {
        "chunk_id": "chunk_2",
        "text": "Machine learning",
        "source": "demo.pdf",
        "page_number": 2
    },
    {
        "chunk_id": "chunk_3",
        "text": "Italian cooking",
        "source": "demo.pdf",
        "page_number": 3
    }
]


# ---------------------------------
# STEP 4: Build FAISS index
# ---------------------------------

dimension = vectors.shape[1]

index = faiss.IndexFlatIP(dimension)

index.add(vectors)

print("Original index created.")

print("Total vectors:", index.ntotal)


# ---------------------------------
# STEP 5: Save FAISS index
# ---------------------------------

faiss.write_index(
    index,
    str(INDEX_PATH)
)

print("\nFAISS index saved successfully.")


# ---------------------------------
# STEP 6: Save metadata
# ---------------------------------

with open(
    METADATA_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        metadata,
        file,
        indent=4,
        ensure_ascii=False
    )

print("Metadata saved successfully.")


# ---------------------------------
# STEP 7: Delete in-memory objects
# ---------------------------------

del index

del metadata

print("\nOriginal objects deleted from memory.")


# ---------------------------------
# STEP 8: Load saved FAISS index
# ---------------------------------

loaded_index = faiss.read_index(
    str(INDEX_PATH)
)

print("\nFAISS index loaded successfully.")

print("Loaded vectors:", loaded_index.ntotal)


# ---------------------------------
# STEP 9: Load saved metadata
# ---------------------------------

with open(
    METADATA_PATH,
    "r",
    encoding="utf-8"
) as file:

    loaded_metadata = json.load(file)

print("Metadata loaded successfully.")

print("Metadata records:", len(loaded_metadata))


# ---------------------------------
# STEP 10: Validate consistency
# ---------------------------------

if loaded_index.ntotal != len(loaded_metadata):

    raise ValueError(
        "Index and metadata count mismatch!"
    )

print("Validation passed.")


# ---------------------------------
# STEP 11: Search the loaded index
# ---------------------------------

query = np.array([
    [1.0, 0.0]
], dtype=np.float32)

scores, indices = loaded_index.search(
    query,
    3
)


# ---------------------------------
# STEP 12: Display results
# ---------------------------------

print("\nSEARCH RESULTS")

print("=" * 50)

for rank, (score, vector_id) in enumerate(
    zip(scores[0], indices[0]),
    start=1
):

    if vector_id == -1:
        continue

    result = loaded_metadata[vector_id]

    print("\nRank:", rank)

    print("Vector ID:", vector_id)

    print("Chunk ID:", result["chunk_id"])

    print("Text:", result["text"])

    print("Source:", result["source"])

    print("Page:", result["page_number"])

    print("Similarity:", round(float(score), 4))

    print("-" * 50)
