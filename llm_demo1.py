
import requests
import time


# ==========================================
# CONFIGURATION
# ==========================================

BASE_URL = "http://localhost:11434"

MODEL_NAME = "llama3.2:1b"

TEMPERATURE = 0.1

TIMEOUT = 180


# ==========================================
# CHECK OLLAMA CONNECTION
# ==========================================

def check_connection():

    print("Checking Ollama connection...")

    response = requests.get(
        f"{BASE_URL}/api/tags",
        timeout=10
    )

    response.raise_for_status()

    data = response.json()

    models = [
        model["name"]
        for model in data.get("models", [])
    ]

    print("Ollama is running.")

    print("Available models:", models)

    if MODEL_NAME not in models:

        raise RuntimeError(
            f"Model {MODEL_NAME} is not installed."
        )

    print("Required model is available.")


# ==========================================
# GENERATE LLM RESPONSE
# ==========================================

def generate_response(prompt):

    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": TEMPERATURE,
            "num_ctx": 2048,
            "num_predict": 200
        }
    }

    start = time.perf_counter()

    response = requests.post(
        f"{BASE_URL}/api/generate",
        json=payload,
        timeout=TIMEOUT
    )

    response.raise_for_status()

    data = response.json()

    elapsed = time.perf_counter() - start

    answer = data["response"]

    generated_tokens = data.get(
        "eval_count", 0
    )

    input_tokens = data.get(
        "prompt_eval_count", 0
    )

    generation_seconds = (
        data.get("eval_duration", 0)
        / 1_000_000_000
    )

    tokens_per_second = (
        generated_tokens / generation_seconds
        if generation_seconds > 0
        else 0
    )

    return {
        "answer": answer,
        "latency_seconds": elapsed,
        "input_tokens": input_tokens,
        "output_tokens": generated_tokens,
        "tokens_per_second": tokens_per_second
    }


# ==========================================
# MAIN APPLICATION
# ==========================================

def main():

    print("=" * 60)

    print("LOCAL LLM DEMONSTRATION")

    print("=" * 60)

    print("Model:", MODEL_NAME)

    print("Temperature:", TEMPERATURE)

    try:

        check_connection()

        print("\nLLM is ready!")

        print("Type 'exit' to quit.")

        while True:

            question = input(
                "\nAsk the LLM: "
            ).strip()

            if question.lower() == "exit":

                print("Goodbye!")

                break

            if not question:

                print("Please enter a question.")

                continue

            print("\nGenerating response...")

            result = generate_response(question)

            print("\n" + "=" * 60)

            print("LLM ANSWER")

            print("=" * 60)

            print(result["answer"])

            print("\n" + "-" * 60)

            print("PERFORMANCE METRICS")

            print("-" * 60)

            print(
                f"Total latency: "
                f"{result['latency_seconds']:.4f} seconds"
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

    except requests.exceptions.ConnectionError:

        print(
            "\nConnection failed. "
            "Make sure Ollama is running."
        )

    except requests.exceptions.Timeout:

        print(
            "\nRequest timed out. "
            "The model may be running slowly."
        )

    except KeyboardInterrupt:

        print("\nApplication stopped.")

    except Exception as error:

        print("\nError:", error)


if __name__ == "__main__":

    main()
