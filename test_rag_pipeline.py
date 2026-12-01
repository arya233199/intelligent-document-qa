
from rag_pipeline import RAGPipeline


# ==========================================
# FAKE RETRIEVER
# ==========================================

class FakeRetriever:

    def __init__(self, chunks):

        self.chunks = chunks

        self.calls = 0

    def retrieve(self, question, top_k=3):

        self.calls += 1

        return self.chunks[:top_k]


# ==========================================
# FAKE LLM
# ==========================================

class FakeLLM:

    def __init__(
        self,
        answer="MSc in Data Science."
    ):

        self.response = answer

        self.calls = 0

        self.last_prompt = None

    def generate(
        self,
        prompt,
        system_prompt=None
    ):

        self.calls += 1

        self.last_prompt = prompt

        return {
            "answer": self.response,
            "latency_seconds": 0.01,
            "input_tokens": 100,
            "output_tokens": 10,
            "tokens_per_second": 20.0,
            "done_reason": "stop"
        }


# ==========================================
# SAMPLE DATA
# ==========================================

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
            "The candidate has experience "
            "in Python and SQL."
        ),
        "similarity": 0.15
    }
]


QUESTION = (
    "What is the candidate's highest qualification?"
)


def main():

    print("=" * 60)

    print("RAG PIPELINE TESTS")

    print("=" * 60)


    # TEST 1: Successful generation

    print("\nTEST 1: Successful generation")

    retriever = FakeRetriever(SAMPLE_CHUNKS)

    llm = FakeLLM()

    pipeline = RAGPipeline(retriever, llm)

    result = pipeline.answer(QUESTION)

    assert result["status"] == "generated"

    assert result["answer"] == "MSc in Data Science."

    assert result["llm_called"] is True

    assert llm.calls == 1

    assert result["chunks_used"] == 2

    assert "MSc" in llm.last_prompt

    print("TEST 1 PASSED")


    # TEST 2: Low similarity

    print("\nTEST 2: Low similarity guardrail")

    low_chunks = [
        {
            **SAMPLE_CHUNKS[0],
            "similarity": 0.10
        }
    ]

    retriever = FakeRetriever(low_chunks)

    llm = FakeLLM()

    pipeline = RAGPipeline(retriever, llm)

    result = pipeline.answer(QUESTION)

    assert result["status"] == "abstained"

    assert result["llm_called"] is False

    assert llm.calls == 0

    print("TEST 2 PASSED")


    # TEST 3: Empty retrieval

    print("\nTEST 3: Empty retrieval")

    retriever = FakeRetriever([])

    llm = FakeLLM()

    pipeline = RAGPipeline(retriever, llm)

    result = pipeline.answer(QUESTION)

    assert result["status"] == "abstained"

    assert llm.calls == 0

    assert result["top_similarity"] is None

    print("TEST 3 PASSED")


    # TEST 4: Empty question

    print("\nTEST 4: Empty question validation")

    retriever = FakeRetriever(SAMPLE_CHUNKS)

    llm = FakeLLM()

    pipeline = RAGPipeline(retriever, llm)

    try:

        pipeline.answer("   ")

    except ValueError:

        assert retriever.calls == 0

        assert llm.calls == 0

        print("TEST 4 PASSED")

    else:

        raise AssertionError(
            "Empty question was accepted."
        )


    # TEST 5: Source tracking

    print("\nTEST 5: Source tracking")

    retriever = FakeRetriever(SAMPLE_CHUNKS)

    llm = FakeLLM()

    pipeline = RAGPipeline(retriever, llm)

    result = pipeline.answer(QUESTION)

    assert result["sources"][0]["document"] == "cv.pdf"

    assert result["sources"][0]["page_number"] == 1

    assert result["sources"][0]["chunk_id"] == "chunk_1"

    print("TEST 5 PASSED")


    # TEST 6: Query-level threshold

    print("\nTEST 6: Query-level threshold")

    retriever = FakeRetriever(SAMPLE_CHUNKS)

    llm = FakeLLM()

    pipeline = RAGPipeline(
        retriever,
        llm,
        similarity_threshold=0.20
    )

    result = pipeline.answer(QUESTION)

    assert result["chunks_used"] == 2

    assert result["sources"][1]["similarity"] == 0.15

    print("TEST 6 PASSED")


    # TEST 7: Model abstention

    print("\nTEST 7: Model abstention")

    retriever = FakeRetriever(SAMPLE_CHUNKS)

    llm = FakeLLM(answer="Not stated.")

    pipeline = RAGPipeline(retriever, llm)

    result = pipeline.answer(QUESTION)

    assert result["status"] == "abstained"

    assert result["llm_called"] is True

    assert llm.calls == 1

    print("TEST 7 PASSED")


    # TEST 8: Context budget

    print("\nTEST 8: Context budget guardrail")

    retriever = FakeRetriever(SAMPLE_CHUNKS)

    llm = FakeLLM()

    pipeline = RAGPipeline(
        retriever,
        llm,
        max_context_chars=10
    )

    result = pipeline.answer(QUESTION)

    assert result["status"] == "abstained"

    assert llm.calls == 0

    print("TEST 8 PASSED")


    # TEST 9: Performance tracking

    print("\nTEST 9: Performance tracking")

    retriever = FakeRetriever(SAMPLE_CHUNKS)

    llm = FakeLLM()

    pipeline = RAGPipeline(retriever, llm)

    result = pipeline.answer(QUESTION)

    performance = result["performance"]

    assert performance["retrieval_seconds"] >= 0

    assert performance["total_seconds"] >= 0

    assert performance["input_tokens"] == 100

    assert performance["output_tokens"] == 10

    print("TEST 9 PASSED")


    # TEST 10: Threshold boundary

    print("\nTEST 10: Threshold boundary")

    boundary_chunks = [
        {
            **SAMPLE_CHUNKS[0],
            "similarity": 0.20
        }
    ]

    retriever = FakeRetriever(boundary_chunks)

    llm = FakeLLM()

    pipeline = RAGPipeline(
        retriever,
        llm,
        similarity_threshold=0.20
    )

    result = pipeline.answer(QUESTION)

    assert result["status"] == "generated"

    assert llm.calls == 1

    print("TEST 10 PASSED")


    print("\n" + "=" * 60)

    print("ALL 10 RAG PIPELINE TESTS PASSED!")

    print("=" * 60)


if __name__ == "__main__":

    main()
