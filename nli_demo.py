
import time
import torch

from sentence_transformers import CrossEncoder


MODEL_NAME = (
    "cross-encoder/nli-MiniLM2-L6-H768"
)


def main():

    print("=" * 65)
    print("NATURAL LANGUAGE INFERENCE DEMO")
    print("=" * 65)

    start = time.perf_counter()

    model = CrossEncoder(
        MODEL_NAME,
        device="cpu",
        max_length=512
    )

    load_time = (
        time.perf_counter() - start
    )

    print(
        "\nModel loading time:",
        f"{load_time:.4f}s"
    )

    labels = model.model.config.id2label

    print("\nModel label mapping:", labels)

    premise = (
        "The candidate completed an MSc "
        "in Data Science."
    )

    hypotheses = [

        "The candidate holds a master's degree.",

        "The candidate never completed an MSc.",

        "The candidate received a distinction."

    ]

    pairs = [
        (premise, hypothesis)
        for hypothesis in hypotheses
    ]

    start = time.perf_counter()

    logits = model.predict(
        pairs,
        batch_size=4,
        activation_fn=torch.nn.Identity(),
        apply_softmax=False,
        show_progress_bar=False
    )

    inference_time = (
        time.perf_counter() - start
    )

    probabilities = torch.softmax(
        torch.as_tensor(logits),
        dim=-1
    )

    for hypothesis, scores in zip(
        hypotheses,
        probabilities
    ):

        print("\n" + "-" * 65)

        print("Premise:", premise)

        print("Hypothesis:", hypothesis)

        for index, score in enumerate(scores):

            print(
                f"{labels[index]}:",
                f"{float(score):.4%}"
            )

        predicted_index = int(
            torch.argmax(scores).item()
        )

        print(
            "Predicted class:",
            labels[predicted_index]
        )

    print(
        "\nTotal inference time:",
        f"{inference_time:.4f}s"
    )

    print("\nNLI DEMO COMPLETE!")


if __name__ == "__main__":

    main()
