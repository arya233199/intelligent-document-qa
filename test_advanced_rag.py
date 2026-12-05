
from advanced_relevance_guard import AdvancedRelevanceGuard
from advanced_rag_pipeline import AdvancedRAGPipeline


class FakeRetriever:

    def __init__(self, chunks):

        self.chunks = chunks

        self.calls = 0

        self.last_performance = {
            "retrieval_seconds": 0.01,
            "reranking_seconds": 0.02,
            "total_seconds": 0.03
        }


    def retrieve(self, question, top_k=3):

        self.calls += 1

        return self.chunks[:top_k]


class FakeLLM:

    def __init__(self, answer="Python and Java."):

        self.response = answer

        self.calls = 0

        self.last_prompt = None


    def generate(self, prompt, system_prompt=None):

        self.calls += 1

        self.last_prompt = prompt

        return {
            "answer": self.response,
            "model": "fake-model",
            "latency_seconds": 0.01,
            "generation_seconds": 0.005,
            "input_tokens": 100,
            "output_tokens": 10,
            "tokens_per_second": 2000,
            "done_reason": "stop"
        }


def make_chunk(
    chunk_id,
    text,
    similarity,
    reranker_score
):

    return {
        "chunk_id": chunk_id,
        "source": "test.pdf",
        "page_number": 1,
        "text": text,
        "similarity": similarity,
        "reranker_score": reranker_score,
        "rrf_score": 0.015,
        "bm25_score": 2.0
    }


def main():

    print("=" * 60)
    print("ADVANCED RAG UNIT TESTS")
    print("=" * 60)

    chunks = [
        make_chunk(
            "c2",
            "Programming: Python and Java.",
            0.30,
            8.0
        ),
        make_chunk(
            "c1",
            "Software development experience.",
            0.80,
            2.0
        )
    ]

    guard = AdvancedRelevanceGuard()

    # TEST 1: Relevant query

    result = guard.evaluate(
        "Python Java",
        chunks
    )

    assert result["accepted"] is True

    print("TEST 1 PASSED - Relevant query")

    # TEST 2: Primary rejection

    result = guard.evaluate(
        "Astronaut",
        [
            make_chunk(
                "c1",
                "Software development",
                0.05,
                -11.5
            )
        ]
    )

    assert result["accepted"] is False

    print("TEST 2 PASSED - Primary rejection")

    # TEST 3: Secondary rejection

    weak_chunks = [
        make_chunk(
            "c1",
            "Software development",
            0.10,
            -9.3
        )
    ]

    result = guard.evaluate(
        "Astronaut",
        weak_chunks
    )

    assert result["accepted"] is False

    assert result[
        "secondary_guard_triggered"
    ] is True

    print("TEST 3 PASSED - Secondary rejection")

    # TEST 4: Keyword evidence

    result = guard.evaluate(
        "Python",
        [
            make_chunk(
                "c1",
                "Python programming",
                0.10,
                -9.3
            )
        ]
    )

    assert result["accepted"] is True

    print("TEST 4 PASSED - Keyword evidence")

    # TEST 5: Semantic evidence

    result = guard.evaluate(
        "Educational qualification",
        [
            make_chunk(
                "c1",
                "MSc in Data Science",
                0.35,
                -10.3
            )
        ]
    )

    assert result["accepted"] is True

    print("TEST 5 PASSED - Semantic evidence")

    # TEST 6: Missing semantic score

    result = guard.evaluate(
        "Python",
        [
            make_chunk(
                "c1",
                "Python programming",
                None,
                5.0
            )
        ]
    )

    assert result["accepted"] is True

    print("TEST 6 PASSED - Missing semantic score")

    # TEST 7: Empty retrieval

    result = guard.evaluate(
        "Python",
        []
    )

    assert result["accepted"] is False

    print("TEST 7 PASSED - Empty retrieval")

    # TEST 8: Disable secondary guard

    primary_only = AdvancedRelevanceGuard(
        use_secondary_guard=False
    )

    result = primary_only.evaluate(
        "Astronaut",
        weak_chunks
    )

    assert result["accepted"] is True

    print("TEST 8 PASSED - Configurable guard")

    # TEST 9: End-to-end generation

    fake_llm = FakeLLM()

    pipeline = AdvancedRAGPipeline(
        retriever=FakeRetriever(chunks),
        llm_client=fake_llm
    )

    result = pipeline.answer(
        "What programming languages are listed?"
    )

    assert result["status"] == "generated"

    assert result["llm_called"] is True

    assert fake_llm.calls == 1

    print("TEST 9 PASSED - Answer generation")

    # TEST 10: Preserve reranked order

    assert result["sources"][0]["chunk_id"] == "c2"

    assert result["sources"][1]["chunk_id"] == "c1"

    print("TEST 10 PASSED - Reranked ordering")

    # TEST 11: Preserve retrieval metadata

    assert result["sources"][0][
        "reranker_score"
    ] == 8.0

    assert result["sources"][0][
        "rrf_score"
    ] == 0.015

    print("TEST 11 PASSED - Retrieval metadata")

    # TEST 12: Correct prompt order

    assert fake_llm.last_prompt.index(
        "Programming: Python"
    ) < fake_llm.last_prompt.index(
        "Software development"
    )

    print("TEST 12 PASSED - Prompt ordering")

    # TEST 13: Rejected query skips LLM

    rejected_llm = FakeLLM()

    rejected_pipeline = AdvancedRAGPipeline(
        retriever=FakeRetriever(weak_chunks),
        llm_client=rejected_llm
    )

    result = rejected_pipeline.answer(
        "Astronaut"
    )

    assert result["status"] == "abstained"

    assert result["llm_called"] is False

    assert rejected_llm.calls == 0

    print("TEST 13 PASSED - LLM bypass")

    # TEST 14: Performance tracking

    assert "guard_seconds" in result["performance"]

    assert "retrieval_performance" in result

    assert result["performance"][
        "total_seconds"
    ] >= 0

    print("TEST 14 PASSED - Performance tracking")

    # TEST 15: Model abstention

    refusal_pipeline = AdvancedRAGPipeline(
        retriever=FakeRetriever(chunks),
        llm_client=FakeLLM("Not stated.")
    )

    result = refusal_pipeline.answer(
        "Python Java"
    )

    assert result["status"] == "abstained"

    assert result["llm_called"] is True

    print("TEST 15 PASSED - Model abstention")

    print("\n" + "=" * 60)
    print("ALL 15 ADVANCED RAG TESTS PASSED!")
    print("=" * 60)


if __name__ == "__main__":

    main()
