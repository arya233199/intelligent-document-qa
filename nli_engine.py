
import time

import numpy as np
import torch

from sentence_transformers import CrossEncoder


class NLIEngine:

    MODEL_NAME = (
        "cross-encoder/nli-MiniLM2-L6-H768"
    )

    REQUIRED_LABELS = {
        "entailment",
        "neutral",
        "contradiction"
    }


    def __init__(
        self,
        model_name=MODEL_NAME,
        batch_size=4,
        max_length=512,
        device="cpu",
        model=None
    ):

        if not isinstance(batch_size, int):

            raise TypeError(
                "Batch size must be an integer."
            )

        if batch_size <= 0:

            raise ValueError(
                "Batch size must be positive."
            )

        if max_length <= 0:

            raise ValueError(
                "Maximum length must be positive."
            )

        self.model_name = model_name

        self.batch_size = batch_size

        self.max_length = max_length

        self.device = device

        start = time.perf_counter()

        if model is None:

            print("Loading NLI model...")

            self.model = CrossEncoder(
                model_name,
                device=device,
                max_length=max_length
            )

        else:

            self.model = model

        self.load_time = (
            time.perf_counter() - start
        )

        self.labels = {

            int(index): str(label).strip().lower()

            for index, label in
            self.model.model.config.id2label.items()

        }

        if (
            set(self.labels.keys()) != {0, 1, 2}
            or set(self.labels.values())
            != self.REQUIRED_LABELS
        ):

            raise ValueError(
                "Invalid NLI model label mapping."
            )

        print("NLI model initialised.")

        print("Labels:", self.labels)

        print(
            "Loading time:",
            f"{self.load_time:.4f}s"
        )


    def validate_text(self, text, name):

        if not isinstance(text, str):

            raise TypeError(
                f"{name} must be a string."
            )

        if not text.strip():

            raise ValueError(
                f"{name} cannot be empty."
            )

        return text.strip()


    def predict_batch(self, pairs):

        if not isinstance(pairs, (list, tuple)):

            raise TypeError(
                "Pairs must be a list or tuple."
            )

        if not pairs:

            return []

        validated_pairs = []

        for pair in pairs:

            if (
                not isinstance(pair, (list, tuple))
                or len(pair) != 2
            ):

                raise ValueError(
                    "Each pair must contain "
                    "a premise and hypothesis."
                )

            premise = self.validate_text(
                pair[0],
                "Premise"
            )

            hypothesis = self.validate_text(
                pair[1],
                "Hypothesis"
            )

            validated_pairs.append(
                (premise, hypothesis)
            )

        start = time.perf_counter()

        logits = self.model.predict(
            validated_pairs,
            batch_size=self.batch_size,
            activation_fn=torch.nn.Identity(),
            apply_softmax=False,
            show_progress_bar=False
        )

        logits = np.asarray(
            logits,
            dtype=np.float32
        )

        expected_shape = (
            len(validated_pairs),
            3
        )

        if logits.shape != expected_shape:

            raise RuntimeError(
                "Unexpected NLI output shape."
            )

        if not np.isfinite(logits).all():

            raise ValueError(
                "NLI model returned invalid scores."
            )

        probabilities = torch.softmax(
            torch.as_tensor(logits),
            dim=-1
        ).cpu().numpy()

        elapsed = (
            time.perf_counter() - start
        )

        results = []

        for index, pair in enumerate(
            validated_pairs
        ):

            scores = {

                self.labels[label_index]:
                    float(probabilities[index][label_index])

                for label_index in range(3)

            }

            predicted_label = max(
                scores,
                key=scores.get
            )

            result = {
                "premise": pair[0],
                "hypothesis": pair[1],
                "label": predicted_label,
                "confidence": scores[predicted_label],
                "entailment": scores["entailment"],
                "neutral": scores["neutral"],
                "contradiction": scores["contradiction"],
                "logits": logits[index].tolist(),
                "batch_latency_seconds": elapsed
            }

            results.append(result)

        return results


    def predict(self, premise, hypothesis):

        results = self.predict_batch(
            [(premise, hypothesis)]
        )

        return results[0]
