
from rag_pipeline import RAGPipeline


class FakeRetriever:

    def retrieve(self, question, top_k=3):

        return [
            {
                "chunk_id": "chunk_1",
                "source": "cv.pdf",
                "page_number": 1,
                "text": (
                    "The candidate knows Python, "
                    "Java, JavaScript and SQL."
                ),
                "similarity": 0.85
            }
        ]


class FakeLLM:

    def __init__(self, always_fail=False):

        self.calls = 0

        self.always_fail = always_fail

    def generate(
        self,
        prompt,
        system_prompt=None
    ):

        self.calls += 1

        if self.calls == 1 or self.always_fail:

            answer = (
                "Python Java JavaScript SQL " * 10
            )

            done_reason = "length"

            output_tokens = 128

        else:

            answer = (
                "Python, Java, JavaScript and SQL."
            )

            done_reason = "stop"

            output_tokens = 10

        return {
            "answer": answer,
            "latency_seconds": 0.01,
            "generation_seconds": 0.01,
            "input_tokens": 100,
            "output_tokens": output_tokens,
            "tokens_per_second": 20.0,
            "done_reason": done_reason
        }


def main():

    question = (
        "What programming languages "
        "does the candidate know?"
    )

    print("=" * 60)
    print("TEST 1: SUCCESSFUL SELF-CORRECTION")
    print("=" * 60)

    llm = FakeLLM()

    pipeline = RAGPipeline(
        retriever=FakeRetriever(),
        llm_client=llm,
        max_retries=1
    )

    result = pipeline.answer(question)

    assert result["status"] == "generated"

    assert result["generation_attempts"] == 2

    assert result["retry_count"] == 1

    assert result["validation"]["valid"] is True

    assert result["performance"]["output_tokens"] == 138

    assert llm.calls == 2

    print("\nFinal answer:", result["answer"])

    print("Attempts:", result["generation_attempts"])

    print("Total output tokens:",
          result["performance"]["output_tokens"])

    print("TEST 1 PASSED")


    print("\n" + "=" * 60)
    print("TEST 2: RETRY LIMIT EXHAUSTED")
    print("=" * 60)

    llm = FakeLLM(always_fail=True)

    pipeline = RAGPipeline(
        retriever=FakeRetriever(),
        llm_client=llm,
        max_retries=1
    )

    result = pipeline.answer(question)

    assert result["status"] == "abstained"

    assert result["generation_attempts"] == 2

    assert result["validation"]["valid"] is False

    assert llm.calls == 2

    print("\nFinal answer:", result["answer"])

    print("TEST 2 PASSED")


    print("\n" + "=" * 60)
    print("TEST 3: RETRIES DISABLED")
    print("=" * 60)

    llm = FakeLLM()

    pipeline = RAGPipeline(
        retriever=FakeRetriever(),
        llm_client=llm,
        max_retries=0
    )

    result = pipeline.answer(question)

    assert result["status"] == "abstained"

    assert result["generation_attempts"] == 1

    assert result["retry_count"] == 0

    assert llm.calls == 1

    print("TEST 3 PASSED")

    print("\nALL 3 RETRY TESTS PASSED!")


if __name__ == "__main__":

    main()
