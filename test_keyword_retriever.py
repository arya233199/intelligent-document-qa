
from keyword_retriever import KeywordRetriever


def make_chunk(chunk_id, text):

    return {
        "chunk_id": chunk_id,
        "source": "test.pdf",
        "page_number": 1,
        "text": text
    }


def expect_error(function, error_type):

    try:

        function()

    except error_type:

        return

    raise AssertionError(
        f"Expected {error_type.__name__}"
    )


def main():

    print("=" * 60)
    print("KEYWORD RETRIEVER TESTS")
    print("=" * 60)

    chunks = [
        make_chunk(
            "c1",
            "Python machine learning data science"
        ),
        make_chunk(
            "c2",
            "Java enterprise software development"
        ),
        make_chunk(
            "c3",
            "Docker Kubernetes container deployment"
        ),
        make_chunk(
            "c4",
            "PostgreSQL pgvector vector search"
        ),
        make_chunk(
            "c5",
            "Python data analysis automation"
        )
    ]

    retriever = KeywordRetriever(chunks)


    # TEST 1: Index construction

    assert retriever.count() == 5

    print("TEST 1 PASSED - Index construction")


    # TEST 2: Exact keyword search

    results = retriever.retrieve(
        "pgvector"
    )

    assert len(results) == 1

    assert results[0]["chunk_id"] == "c4"

    print("TEST 2 PASSED - Exact keyword search")


    # TEST 3: Multiple keyword search

    results = retriever.retrieve(
        "Python machine learning"
    )

    assert results[0]["chunk_id"] == "c1"

    print("TEST 3 PASSED - Multiple keywords")


    # TEST 4: Case insensitivity

    results = retriever.retrieve(
        "DOCKER"
    )

    assert results[0]["chunk_id"] == "c3"

    print("TEST 4 PASSED - Case insensitivity")


    # TEST 5: Technical tokenisation

    tokens = retriever.tokenise(
        "C++, C#, .NET, Python, 93.12%"
    )

    assert tokens == [
        "c++",
        "c#",
        ".net",
        "python",
        "93.12%"
    ]

    print("TEST 5 PASSED - Technical tokenisation")


    # TEST 6: No keyword match

    results = retriever.retrieve(
        "astronaut"
    )

    assert results == []

    print("TEST 6 PASSED - No match")


    # TEST 7: Top-K limit

    results = retriever.retrieve(
        "Python",
        top_k=1
    )

    assert len(results) == 1

    print("TEST 7 PASSED - Top-K limit")


    # TEST 8: Oversized Top-K

    results = retriever.retrieve(
        "Python",
        top_k=100
    )

    assert len(results) == 2

    print("TEST 8 PASSED - Oversized Top-K")


    # TEST 9: Empty question

    expect_error(
        lambda: retriever.retrieve(""),
        ValueError
    )

    print("TEST 9 PASSED - Empty question")


    # TEST 10: Invalid Top-K

    expect_error(
        lambda: retriever.retrieve(
            "Python",
            top_k=0
        ),
        ValueError
    )

    print("TEST 10 PASSED - Invalid Top-K")


    # TEST 11: Empty document collection

    expect_error(
        lambda: KeywordRetriever([]),
        ValueError
    )

    print("TEST 11 PASSED - Empty collection")


    # TEST 12: Metadata preservation

    results = retriever.retrieve(
        "pgvector"
    )

    result = results[0]

    assert result["source"] == "test.pdf"

    assert result["page_number"] == 1

    assert result["keyword_rank"] == 1

    assert "bm25_score" in result

    assert "pgvector" in result["matched_terms"]

    print("TEST 12 PASSED - Metadata preservation")


    # TEST 13: Duplicate chunk IDs

    expect_error(
        lambda: KeywordRetriever([
            chunks[0],
            chunks[0]
        ]),
        ValueError
    )

    print("TEST 13 PASSED - Duplicate IDs")


    # TEST 14: Original metadata unchanged

    retriever.retrieve("Python")

    assert "bm25_score" not in chunks[0]

    assert "keyword_rank" not in chunks[0]

    print("TEST 14 PASSED - Metadata isolation")


    print("\n" + "=" * 60)

    print("ALL 14 KEYWORD RETRIEVER TESTS PASSED!")

    print("=" * 60)


if __name__ == "__main__":

    main()
