
import math

from hybrid_retriever import HybridRetriever


class FakeRetriever:

    def __init__(self, results):

        self.results = results

        self.calls = 0

        self.last_question = None

        self.last_top_k = None


    def retrieve(self, question, top_k=3):

        self.calls += 1

        self.last_question = question

        self.last_top_k = top_k

        return self.results[:top_k]


def make_chunk(chunk_id, text, **scores):

    return {
        "chunk_id": chunk_id,
        "source": "test.pdf",
        "page_number": 1,
        "text": text,
        **scores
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
    print("HYBRID RETRIEVER TESTS")
    print("=" * 60)

    semantic_chunks = [
        make_chunk(
            "c1",
            "MSc in Data Science",
            similarity=0.85
        ),
        make_chunk(
            "c2",
            "Python and SQL",
            similarity=0.75
        ),
        make_chunk(
            "c3",
            "Docker Kubernetes",
            similarity=0.60
        )
    ]

    keyword_chunks = [
        make_chunk(
            "c2",
            "Python and SQL",
            bm25_score=5.0,
            matched_terms=["python", "sql"]
        ),
        make_chunk(
            "c4",
            "Java development",
            bm25_score=3.0
        )
    ]

    semantic = FakeRetriever(
        semantic_chunks
    )

    keyword = FakeRetriever(
        keyword_chunks
    )

    hybrid = HybridRetriever(
        semantic,
        keyword,
        candidate_k=5
    )


    # TEST 1: Shared chunk ranks first

    results = hybrid.retrieve(
        "Python SQL"
    )

    assert results[0]["chunk_id"] == "c2"

    print("TEST 1 PASSED - Fusion ranking")


    # TEST 2: Correct RRF calculation

    expected = (
        0.5 / 62
        + 0.5 / 61
    )

    assert math.isclose(
        results[0]["rrf_score"],
        expected
    )

    print("TEST 2 PASSED - RRF calculation")


    # TEST 3: Duplicate elimination

    results = hybrid.retrieve(
        "Python SQL",
        top_k=10
    )

    ids = [
        result["chunk_id"]
        for result in results
    ]

    assert len(ids) == len(set(ids))

    assert len(ids) == 4

    print("TEST 3 PASSED - Deduplication")


    # TEST 4: Metadata preservation

    first = results[0]

    assert first["source"] == "test.pdf"

    assert first["page_number"] == 1

    assert first["similarity"] == 0.75

    assert first["bm25_score"] == 5.0

    assert first["semantic_rank"] == 2

    assert first["keyword_rank"] == 1

    print("TEST 4 PASSED - Metadata preservation")


    # TEST 5: Final Top-K limit

    results = hybrid.retrieve(
        "Python SQL",
        top_k=1
    )

    assert len(results) == 1

    print("TEST 5 PASSED - Top-K limit")


    # TEST 6: Candidate depth

    hybrid.retrieve(
        "Python SQL",
        top_k=3
    )

    assert semantic.last_top_k == 5

    assert keyword.last_top_k == 5

    print("TEST 6 PASSED - Candidate depth")


    # TEST 7: Query preprocessing

    hybrid.retrieve(
        "What is the Python and SQL experience?"
    )

    assert keyword.last_question == (
        "python sql experience"
    )

    assert semantic.last_question == (
        "What is the Python and SQL experience?"
    )

    print("TEST 7 PASSED - Query preprocessing")


    # TEST 8: Empty keyword results

    semantic_only_results = hybrid.fuse_results(
        semantic_chunks,
        [],
        top_k=3
    )

    assert len(semantic_only_results) == 3

    assert semantic_only_results[0]["chunk_id"] == "c1"

    print("TEST 8 PASSED - Empty keyword results")


    # TEST 9: Empty semantic results

    keyword_only_results = hybrid.fuse_results(
        [],
        keyword_chunks,
        top_k=3
    )

    assert len(keyword_only_results) == 2

    assert keyword_only_results[0]["chunk_id"] == "c2"

    print("TEST 9 PASSED - Empty semantic results")


    # TEST 10: Both rankings empty

    assert hybrid.fuse_results(
        [],
        []
    ) == []

    print("TEST 10 PASSED - Empty rankings")


    # TEST 11: Semantic weight 100%

    semantic_only = HybridRetriever(
        semantic,
        keyword,
        semantic_weight=1.0
    )

    previous_calls = keyword.calls

    results = semantic_only.retrieve(
        "Python"
    )

    assert results[0]["chunk_id"] == "c1"

    assert keyword.calls == previous_calls

    print("TEST 11 PASSED - Semantic-only mode")


    # TEST 12: Keyword weight 100%

    keyword_only = HybridRetriever(
        semantic,
        keyword,
        semantic_weight=0.0
    )

    previous_calls = semantic.calls

    results = keyword_only.retrieve(
        "Python"
    )

    assert results[0]["chunk_id"] == "c2"

    assert semantic.calls == previous_calls

    print("TEST 12 PASSED - Keyword-only mode")


    # TEST 13: Invalid configuration

    expect_error(
        lambda: HybridRetriever(
            semantic,
            keyword,
            semantic_weight=1.5
        ),
        ValueError
    )

    expect_error(
        lambda: HybridRetriever(
            semantic,
            keyword,
            rrf_k=0
        ),
        ValueError
    )

    print("TEST 13 PASSED - Invalid configuration")


    # TEST 14: Invalid queries

    expect_error(
        lambda: hybrid.retrieve(""),
        ValueError
    )

    expect_error(
        lambda: hybrid.retrieve(
            "Python",
            top_k=0
        ),
        ValueError
    )

    print("TEST 14 PASSED - Invalid queries")


    # TEST 15: Original data unchanged

    assert "rrf_score" not in semantic_chunks[0]

    assert "hybrid_rank" not in keyword_chunks[0]

    print("TEST 15 PASSED - Metadata isolation")


    # TEST 16: Duplicate within one ranking

    results = hybrid.fuse_results(
        [
            semantic_chunks[0],
            semantic_chunks[0]
        ],
        [],
        top_k=3
    )

    assert len(results) == 1

    assert math.isclose(
        results[0]["rrf_score"],
        0.5 / 61
    )

    print("TEST 16 PASSED - Duplicate contribution protection")


    # TEST 17: Stop-word-only query

    previous_calls = keyword.calls

    hybrid.retrieve(
        "the is a an"
    )

    assert keyword.calls == previous_calls

    print("TEST 17 PASSED - Empty processed query")


    print("\n" + "=" * 60)
    print("ALL 17 HYBRID RETRIEVER TESTS PASSED!")
    print("=" * 60)


if __name__ == "__main__":

    main()
