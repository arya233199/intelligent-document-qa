
from pathlib import Path

from vector_store import VectorStore

STORAGE_DIR = (
    Path(__file__).resolve().parent
    / "demo_storage"
    / "vector_store_test"
)

def save_test():

    print("=" * 50)
    print("TEST 1: SAVING VECTORSTORE")
    print("=" * 50)

    store = VectorStore(dimension=2)

    vectors = [
        [1.0, 0.0],
        [0.6, 0.8],
        [0.0, 1.0]
    ]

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

    store.add(vectors, metadata)

    assert store.count() == 3

    store.save(STORAGE_DIR)

    print("\nSAVE TEST PASSED!")

def load_test():

    print("=" * 50)
    print("TEST 2: LOADING VECTORSTORE")
    print("=" * 50)

    store = VectorStore.load(STORAGE_DIR)

    assert store.count() == 3

    assert store.dimension == 2

    results = store.search(
        [1.0, 0.0],
        top_k=3
    )

    assert len(results) == 3

    assert results[0]["chunk_id"] == "chunk_1"

    assert abs(
        results[0]["similarity"] - 1.0
    ) < 0.0001

    assert results[1]["chunk_id"] == "chunk_2"

    assert abs(
        results[1]["similarity"] - 0.6
    ) < 0.0001

    assert results[2]["chunk_id"] == "chunk_3"

    assert abs(
        results[2]["similarity"]
    ) < 0.0001

    print("\nSEARCH RESULTS")

    for rank, result in enumerate(
        results,
        start=1
    ):

        print("\nRank:", rank)

        print("Chunk ID:", result["chunk_id"])

        print("Text:", result["text"])

        print(
            "Similarity:",
            round(result["similarity"], 4)
        )

    print("\nLOAD TEST PASSED!")

    print("All validation checks passed.")

if __name__ == "__main__":

    print("1. Save VectorStore")
    print("2. Load VectorStore")

    choice = input(
        "\nSelect an option: "
    ).strip()

    if choice == "1":

        save_test()

    elif choice == "2":

        load_test()

    else:

        print("Invalid option.")