
from llm_client import LLMClient


def print_result(result):

    print("\nAnswer:")

    print(result["answer"])

    print("\nPerformance:")

    print(
        f"Total latency: "
        f"{result['latency_seconds']:.4f} s"
    )

    print(
        f"Model loading: "
        f"{result['model_load_seconds']:.4f} s"
    )

    print(
        f"Prompt processing: "
        f"{result['prompt_processing_seconds']:.4f} s"
    )

    print(
        f"Token generation: "
        f"{result['generation_seconds']:.4f} s"
    )

    print(
        "Input tokens:",
        result["input_tokens"]
    )

    print(
        "Output tokens:",
        result["output_tokens"]
    )

    print(
        f"Generation speed: "
        f"{result['tokens_per_second']:.2f} tokens/sec"
    )

    print(
        "Completion reason:",
        result["done_reason"]
    )


def main():

    print("=" * 60)

    print("LLM CLIENT INTEGRATION TEST")

    print("=" * 60)

    client = LLMClient()

    # TEST 1: Connection

    print("\nTEST 1: Connection")

    assert client.check_connection()

    print("TEST 1 PASSED")


    # TEST 2: Basic generation

    print("\nTEST 2: Basic generation")

    result = client.generate(
        "What is FAISS? Answer in one sentence."
    )

    assert result["answer"]

    print_result(result)

    print("\nTEST 2 PASSED")


    # TEST 3: Grounded generation

    print("\nTEST 3: Grounded generation")

    system_prompt = (
        "You are a document question-answering assistant. "
        "Answer using only the supplied context. "
        "If the answer is not present, respond with "
        "'The document does not contain this information.' "
        "Keep your answer concise."
    )

    prompt = (
        "Context:\n"
        "The candidate completed an MSc in Data Science "
        "at Technological University Dublin.\n\n"
        "Question:\n"
        "What is the candidate's highest qualification?"
    )

    result = client.generate(
        prompt,
        system_prompt=system_prompt
    )

    assert result["answer"]

    print_result(result)

    print("\nTEST 3 EXECUTED")


    # TEST 4: Unsupported question

    print("\nTEST 4: Unsupported question")

    prompt = (
        "Context:\n"
        "The candidate completed an MSc in Data Science "
        "at Technological University Dublin.\n\n"
        "Question:\n"
        "Which medical school did the candidate attend?"
    )

    result = client.generate(
        prompt,
        system_prompt=system_prompt
    )

    assert result["answer"]

    print_result(result)

    print("\nTEST 4 EXECUTED")


    # TEST 5: Empty prompt validation

    print("\nTEST 5: Empty prompt validation")

    try:

        client.generate("   ")

    except ValueError:

        print("TEST 5 PASSED")

    else:

        raise AssertionError(
            "Empty prompt was not rejected."
        )


    print("\n" + "=" * 60)

    print("ALL INTEGRATION CHECKS COMPLETED")

    print("Manually verify the answers from tests 3 and 4.")

    print("=" * 60)


if __name__ == "__main__":

    main()
