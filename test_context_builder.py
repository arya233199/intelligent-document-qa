
from context_builder import ContextBuilder


SAMPLE_CHUNKS = [
    {
        "chunk_id": "chunk_1",
        "source": "cv.pdf",
        "page_number": 1,
        "text": (
            "The candidate completed an MSc "
            "in Data Science at TU Dublin."
        ),
        "similarity": 0.82
    },
    {
        "chunk_id": "chunk_2",
        "source": "cv.pdf",
        "page_number": 1,
        "text": (
            "The candidate holds a Bachelor's "
            "degree in Computer Engineering."
        ),
        "similarity": 0.74
    },
    {
        "chunk_id": "chunk_3",
        "source": "cv.pdf",
        "page_number": 1,
        "text": (
            "The candidate has experience "
            "in Python and SQL."
        ),
        "similarity": 0.61
    }
]


def main():

    print("=" * 60)

    print("CONTEXT BUILDER TESTS")

    print("=" * 60)

    builder = ContextBuilder()


    # TEST 1: Normal context construction

    print("\nTEST 1: Normal context construction")

    result = builder.build(SAMPLE_CHUNKS)

    assert result["chunks_used"] == 3

    assert len(result["sources"]) == 3

    assert "MSc in Data Science" in result["context"]

    assert "[Source 1]" in result["context"]

    assert "[Source 3]" in result["context"]

    print("\nGenerated context:\n")

    print(result["context"])

    print("\nCharacters:", result["context_chars"])

    print("Words:", result["context_words"])

    print("\nTEST 1 PASSED")


    # TEST 2: Duplicate chunks

    print("\nTEST 2: Duplicate chunk removal")

    duplicate_chunks = [
        SAMPLE_CHUNKS[0],
        SAMPLE_CHUNKS[0],
        SAMPLE_CHUNKS[1]
    ]

    result = builder.build(duplicate_chunks)

    assert result["chunks_used"] == 2

    print("TEST 2 PASSED")


    # TEST 3: Empty retrieval results

    print("\nTEST 3: Empty retrieval results")

    result = builder.build([])

    assert result["context"] == ""

    assert result["chunks_used"] == 0

    assert result["sources"] == []

    print("TEST 3 PASSED")


    # TEST 4: Context budget

    print("\nTEST 4: Context budget enforcement")

    small_builder = ContextBuilder(
        max_context_chars=150
    )

    result = small_builder.build(SAMPLE_CHUNKS)

    assert result["context_chars"] <= 150

    assert result["chunks_used"] == 1

    print("Chunks included:", result["chunks_used"])

    print("Context characters:", result["context_chars"])

    print("TEST 4 PASSED")


    # TEST 5: Empty chunk text

    print("\nTEST 5: Empty chunk handling")

    empty_chunk = {
        **SAMPLE_CHUNKS[0],
        "chunk_id": "empty_chunk",
        "text": "   "
    }

    result = builder.build([
        empty_chunk,
        SAMPLE_CHUNKS[1]
    ])

    assert result["chunks_used"] == 1

    assert result["sources"][0]["chunk_id"] == "chunk_2"

    print("TEST 5 PASSED")


    # TEST 6: Missing metadata

    print("\nTEST 6: Missing metadata validation")

    try:

        builder.build([
            {"text": "Incomplete chunk"}
        ])

    except ValueError:

        print("TEST 6 PASSED")

    else:

        raise AssertionError(
            "Invalid chunk was not rejected."
        )


    # TEST 7: Source tracking

    print("\nTEST 7: Source tracking")

    result = builder.build(SAMPLE_CHUNKS)

    first_source = result["sources"][0]

    assert first_source["source_id"] == 1

    assert first_source["document"] == "cv.pdf"

    assert first_source["page_number"] == 1

    assert first_source["chunk_id"] == "chunk_1"

    assert first_source["similarity"] == 0.82

    print("TEST 7 PASSED")


    print("\n" + "=" * 60)

    print("ALL 7 CONTEXT BUILDER TESTS PASSED!")

    print("=" * 60)


if __name__ == "__main__":

    main()
