
from prompt_builder import PromptBuilder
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
            "The candidate has experience "
            "in Python and SQL."
        ),
        "similarity": 0.71
    }
]


def expect_error(function, error_type):

    try:

        function()

    except error_type:

        return

    raise AssertionError(
        f"Expected {error_type.__name__}."
    )


def main():

    print("=" * 60)

    print("PROMPT BUILDER TESTS")

    print("=" * 60)

    builder = PromptBuilder()

    context = (
        "The candidate completed an MSc "
        "in Data Science at TU Dublin."
    )

    question = (
        "What is the candidate's "
        "highest qualification?"
    )


    # TEST 1: Normal prompt construction

    print("\nTEST 1: Normal prompt construction")

    result = builder.build(question, context)

    assert question in result["user_prompt"]

    assert context in result["user_prompt"]

    assert "Context:" in result["user_prompt"]

    assert "Question:" in result["user_prompt"]

    print("\nSystem prompt:")

    print(result["system_prompt"])

    print("\nUser prompt:")

    print(result["user_prompt"])

    print("\nTEST 1 PASSED")


    # TEST 2: Empty question

    print("\nTEST 2: Empty question")

    expect_error(
        lambda: builder.build("   ", context),
        ValueError
    )

    print("TEST 2 PASSED")


    # TEST 3: Empty context

    print("\nTEST 3: Empty context")

    expect_error(
        lambda: builder.build(question, ""),
        ValueError
    )

    print("TEST 3 PASSED")


    # TEST 4: Invalid input type

    print("\nTEST 4: Invalid input type")

    expect_error(
        lambda: builder.build(123, context),
        TypeError
    )

    expect_error(
        lambda: builder.build(question, None),
        TypeError
    )

    print("TEST 4 PASSED")


    # TEST 5: Question length limit

    print("\nTEST 5: Question length limit")

    expect_error(
        lambda: builder.build("A" * 501, context),
        ValueError
    )

    print("TEST 5 PASSED")


    # TEST 6: Custom system prompt

    print("\nTEST 6: Custom system prompt")

    custom_builder = PromptBuilder(
        system_prompt="Answer in one sentence."
    )

    result = custom_builder.build(
        question,
        context
    )

    assert result["system_prompt"] == (
        "Answer in one sentence."
    )

    print("TEST 6 PASSED")


    # TEST 7: Whitespace handling

    print("\nTEST 7: Whitespace handling")

    result = builder.build(
        "  " + question + "  ",
        "  " + context + "  "
    )

    assert result["question"] == question

    assert result["context_chars"] == len(context)

    print("TEST 7 PASSED")


    # TEST 8: Prompt metadata

    print("\nTEST 8: Prompt metadata")

    result = builder.build(question, context)

    assert result["prompt_chars"] == len(
        result["user_prompt"]
    )

    assert result["total_chars"] == (
        len(result["system_prompt"])
        + len(result["user_prompt"])
    )

    print("TEST 8 PASSED")


    # TEST 9: Context builder integration

    print("\nTEST 9: Context builder integration")

    context_builder = ContextBuilder()

    context_result = context_builder.build(
        SAMPLE_CHUNKS
    )

    prompt_result = builder.build(
        question,
        context_result["context"]
    )

    assert "[Source 1]" in prompt_result["user_prompt"]

    assert "[Source 2]" in prompt_result["user_prompt"]

    assert "MSc" in prompt_result["user_prompt"]

    print("\nIntegrated prompt:")

    print(prompt_result["user_prompt"])

    print("\nTEST 9 PASSED")


    # TEST 10: Default configuration

    print("\nTEST 10: Default configuration")

    assert builder.system_prompt == (
        "Read the context and answer the question. "
        "If the answer is missing, say Not stated."
    )

    assert builder.max_question_chars == 500

    print("TEST 10 PASSED")


    print("\n" + "=" * 60)

    print("ALL 10 PROMPT BUILDER TESTS PASSED!")

    print("=" * 60)


if __name__ == "__main__":

    main()
