import math

from reranker import Reranker, RerankedRetriever


class FakeModel:

    def __init__(self, scores):

        self.scores = scores

        self.calls = 0

        self.last_pairs = []

        self.last_batch_size = None


    def predict(
        self,
        pairs,
        batch_size=4,
        show_progress_bar=False
    ):

        self.calls += 1

        self.last_pairs = pairs

        self.last_batch_size = batch_size

        return self.scores[:len(pairs)]


class FakeRetriever:

    def __init__(self, chunks):

        self.chunks = chunks

        self.last_top_k = None


    def retrieve(self, question, top_k=3):

        self.last_top_k = top_k

        return self.chunks[:top_k]


def make_chunk(chunk_id, text):

    return {
        "chunk_id": chunk_id,
        "source": "test.pdf",
        "page_number": 1,
        "text": text,
        "similarity": 0.5,
        "rrf_score": 0.015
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
    print("RERANKER UNIT TESTS")
    print("=" * 60)

    chunks = [
        make_chunk("c1", "Software development"),
        make_chunk("c2", "Python Java SQL"),
        make_chunk("c3", "Cloud certifications")
    ]

    fake_model = FakeModel(
        [2.0, 9.0, -1.0]
    )

    reranker = Reranker(
        model=fake_model
    )

    # TEST 1: Correct ranking

    results = reranker.rerank(
        "Programming languages",
        chunks
    )

    assert results[0]["chunk_id"] == "c2"

    print("TEST 1 PASSED - Correct ranking")

    # TEST 2: Score preservation

    assert results[0]["reranker_score"] == 9.0

    print("TEST 2 PASSED - Score preservation")

    # TEST 3: Original rank

    assert results[0]["original_rank"] == 2

    assert results[0]["reranker_rank"] == 1

    print("TEST 3 PASSED - Rank tracking")

    # TEST 4: Metadata preservation

    assert results[0]["source"] == "test.pdf"

    assert results[0]["rrf_score"] == 0.015

    assert results[0]["similarity"] == 0.5

    print("TEST 4 PASSED - Metadata preservation")

    # TEST 5: Top-K limit

    results = reranker.rerank(
        "Programming",
        chunks,
        top_k=1
    )

    assert len(results) == 1

    print("TEST 5 PASSED - Top-K limit")

    # TEST 6: Empty candidates

    previous_calls = fake_model.calls

    assert reranker.rerank(
        "Programming",
        []
    ) == []

    assert fake_model.calls == previous_calls

    print("TEST 6 PASSED - Empty candidates")

    # TEST 7: Duplicate candidates

    results = reranker.rerank(
        "Programming",
        [chunks[0], chunks[0], chunks[1]]
    )

    assert len(results) == 2

    print("TEST 7 PASSED - Duplicate elimination")

    # TEST 8: Invalid question

    expect_error(
        lambda: reranker.rerank("", chunks),
        ValueError
    )

    print("TEST 8 PASSED - Invalid question")

    # TEST 9: Invalid Top-K

    expect_error(
        lambda: reranker.rerank(
            "Programming",
            chunks,
            top_k=0
        ),
        ValueError
    )

    print("TEST 9 PASSED - Invalid Top-K")

    # TEST 10: Original chunks unchanged

    assert "reranker_score" not in chunks[0]

    assert "reranker_rank" not in chunks[0]

    print("TEST 10 PASSED - Metadata isolation")

    # TEST 11: Question-document pairs

    reranker.rerank(
        "Programming languages",
        chunks
    )

    assert fake_model.last_pairs[0] == (
        "Programming languages",
        "Software development"
    )

    print("TEST 11 PASSED - Input pair construction")

    # TEST 12: Batch size

    assert fake_model.last_batch_size == 4

    print("TEST 12 PASSED - Batch configuration")

    # TEST 13: Negative scores

    results = reranker.rerank(
        "Programming",
        chunks
    )

    assert results[-1]["reranker_score"] == -1.0

    print("TEST 13 PASSED - Negative scores")

    # TEST 14: Non-finite scores

    invalid_reranker = Reranker(
        model=FakeModel([math.nan])
    )

    expect_error(
        lambda: invalid_reranker.rerank(
            "Programming",
            [chunks[0]]
        ),
        ValueError
    )

    print("TEST 14 PASSED - Invalid scores")

    # TEST 15: Score count mismatch

    invalid_reranker = Reranker(
        model=FakeModel([1.0])
    )

    expect_error(
        lambda: invalid_reranker.rerank(
            "Programming",
            chunks
        ),
        RuntimeError
    )

    print("TEST 15 PASSED - Score count validation")

    # TEST 16: Retriever integration

    fake_retriever = FakeRetriever(chunks)

    combined = RerankedRetriever(
        retriever=fake_retriever,
        reranker=reranker,
        candidate_k=10
    )

    results = combined.retrieve(
        "Programming languages",
        top_k=2
    )

    assert results[0]["chunk_id"] == "c2"

    assert len(results) == 2

    assert fake_retriever.last_top_k == 10

    print("TEST 16 PASSED - Retriever integration")

    # TEST 17: Performance tracking

    performance = combined.last_performance

    assert performance["candidates_received"] == 3

    assert performance["results_returned"] == 2

    assert performance["total_seconds"] >= 0

    print("TEST 17 PASSED - Performance tracking")

    print("\n" + "=" * 60)
    print("ALL 17 RERANKER TESTS PASSED!")
    print("=" * 60)


if __name__ == "__main__":

    main()