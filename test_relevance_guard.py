
import math

from relevance_guard import RelevanceGuard


def make_chunk(chunk_id, score):

    return {
        "chunk_id": chunk_id,
        "source": "test.pdf",
        "page_number": 1,
        "text": "Sample document content.",
        "reranker_score": score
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
    print("RELEVANCE GUARD UNIT TESTS")
    print("=" * 60)

    # Zero is only a unit-test threshold.
    # Production threshold comes from calibration.

    guard = RelevanceGuard(
        threshold=0.0
    )

    # TEST 1: Relevant evidence

    result = guard.evaluate([
        make_chunk("c1", 8.5)
    ])

    assert result["accepted"] is True

    print("TEST 1 PASSED - Relevant evidence")

    # TEST 2: Irrelevant evidence

    result = guard.evaluate([
        make_chunk("c1", -4.2)
    ])

    assert result["accepted"] is False

    print("TEST 2 PASSED - Irrelevant evidence")

    # TEST 3: Empty candidates

    result = guard.evaluate([])

    assert result["accepted"] is False

    assert result["top_score"] is None

    print("TEST 3 PASSED - Empty candidates")

    # TEST 4: Boundary threshold

    result = guard.evaluate([
        make_chunk("c1", 0.0)
    ])

    assert result["accepted"] is True

    print("TEST 4 PASSED - Threshold boundary")

    # TEST 5: Maximum score selection

    result = guard.evaluate([
        make_chunk("c1", 2.0),
        make_chunk("c2", 7.0),
        make_chunk("c3", -1.0)
    ])

    assert result["top_score"] == 7.0

    print("TEST 5 PASSED - Maximum score")

    # TEST 6: Preserve reranked ordering

    chunks = [
        make_chunk("c2", 9.0),
        make_chunk("c1", 5.0),
        make_chunk("c3", 1.0)
    ]

    result = guard.evaluate(chunks)

    assert [
        chunk["chunk_id"]
        for chunk in result["chunks"]
    ] == ["c2", "c1", "c3"]

    print("TEST 6 PASSED - Order preservation")

    # TEST 7: Query-level gating

    result = guard.evaluate([
        make_chunk("c1", 8.0),
        make_chunk("c2", -2.0)
    ])

    assert result["accepted"] is True

    assert len(result["chunks"]) == 2

    print("TEST 7 PASSED - Query-level gating")

    # TEST 8: Rejected evidence removed

    result = guard.evaluate([
        make_chunk("c1", -5.0)
    ])

    assert result["chunks"] == []

    print("TEST 8 PASSED - Evidence rejection")

    # TEST 9: Missing score

    expect_error(
        lambda: guard.evaluate([
            {"chunk_id": "c1"}
        ]),
        ValueError
    )

    print("TEST 9 PASSED - Missing score")

    # TEST 10: Invalid score

    expect_error(
        lambda: guard.evaluate([
            make_chunk("c1", math.nan)
        ]),
        ValueError
    )

    print("TEST 10 PASSED - Invalid score")

    # TEST 11: Invalid threshold

    expect_error(
        lambda: RelevanceGuard(math.inf),
        ValueError
    )

    print("TEST 11 PASSED - Invalid threshold")

    # TEST 12: Alternative score field

    cosine_guard = RelevanceGuard(
        threshold=0.20,
        score_field="similarity"
    )

    result = cosine_guard.evaluate([
        {
            "chunk_id": "c1",
            "similarity": 0.45
        }
    ])

    assert result["accepted"] is True

    print("TEST 12 PASSED - Alternative score field")

    print("\n" + "=" * 60)
    print("ALL 12 RELEVANCE GUARD TESTS PASSED!")
    print("=" * 60)


if __name__ == "__main__":

    main()
