
import time
import numpy as np

from embeddings import EmbeddingEngine


MODEL_NAME = (
    "sentence-transformers/all-MiniLM-L6-v2"
)


EXPERIMENTS = [

    {
        "name": "Numerical Accuracy",

        "evidence": (
            "The multimodal CNN achieved "
            "an accuracy of 93.12%."
        ),

        "answers": [

            {
                "text": (
                    "The multimodal CNN achieved "
                    "an accuracy of 93.12%."
                ),
                "label": "SUPPORTED"
            },

            {
                "text": (
                    "The multimodal CNN achieved "
                    "an accuracy of 98.12%."
                ),
                "label": "CONTRADICTED"
            },

            {
                "text": (
                    "The multimodal CNN achieved "
                    "an accuracy of 93.12% "
                    "on a dataset of 1 million images."
                ),
                "label": "PARTIALLY UNSUPPORTED"
            },

            {
                "text": (
                    "The candidate enjoys Italian cooking."
                ),
                "label": "UNSUPPORTED"
            }
        ]
    },

    {
        "name": "Educational Qualification",

        "evidence": (
            "The candidate completed an MSc "
            "in Computer Science at "
            "Technological University Dublin."
        ),

        "answers": [

            {
                "text": (
                    "The candidate holds a master's "
                    "degree in Computer Science."
                ),
                "label": "SUPPORTED"
            },

            {
                "text": (
                    "The candidate completed a PhD "
                    "in Computer Science at "
                    "Technological University Dublin."
                ),
                "label": "UNSUPPORTED"
            },

            {
                "text": (
                    "The candidate did not complete "
                    "an MSc in Computer Science."
                ),
                "label": "CONTRADICTED"
            },

            {
                "text": (
                    "The candidate completed an MSc "
                    "in Computer Science with distinction."
                ),
                "label": "PARTIALLY UNSUPPORTED"
            }
        ]
    },

    {
        "name": "Programming Languages",

        "evidence": (
            "Programming languages: Python, Java, "
            "JavaScript and SQL. "
            "Tools: Docker and Kubernetes. "
            "Concepts: REST APIs and "
            "Object-Oriented Programming."
        ),

        "answers": [

            {
                "text": (
                    "The candidate knows Python, "
                    "Java, JavaScript and SQL."
                ),
                "label": "SUPPORTED"
            },

            {
                "text": (
                    "The candidate's programming "
                    "languages include Python, Java, "
                    "JavaScript, SQL and Docker."
                ),
                "label": "CATEGORY ERROR"
            },

            {
                "text": (
                    "The candidate knows Python."
                ),
                "label": "SUPPORTED BUT INCOMPLETE"
            },

            {
                "text": (
                    "The candidate knows Python, "
                    "Java, JavaScript, SQL and Rust."
                ),
                "label": "PARTIALLY UNSUPPORTED"
            }
        ]
    },

    {
        "name": "Negation",

        "evidence": (
            "The candidate has experience "
            "with Python programming."
        ),

        "answers": [

            {
                "text": (
                    "The candidate has experience "
                    "with Python programming."
                ),
                "label": "SUPPORTED"
            },

            {
                "text": (
                    "The candidate has no experience "
                    "with Python programming."
                ),
                "label": "CONTRADICTED"
            },

            {
                "text": (
                    "The candidate has worked "
                    "with Python."
                ),
                "label": "SUPPORTED"
            },

            {
                "text": (
                    "The candidate has experience "
                    "with commercial aviation."
                ),
                "label": "UNSUPPORTED"
            }
        ]
    }
]


def cosine_similarity(vector_a, vector_b):

    vector_a = np.asarray(
        vector_a,
        dtype=np.float32
    )

    vector_b = np.asarray(
        vector_b,
        dtype=np.float32
    )

    denominator = (
        np.linalg.norm(vector_a)
        * np.linalg.norm(vector_b)
    )

    if denominator == 0:

        raise ValueError(
            "Cannot compare zero vectors."
        )

    return float(
        np.dot(vector_a, vector_b)
        / denominator
    )


def run_experiment(engine, experiment):

    print("\n" + "=" * 70)

    print(
        "EXPERIMENT:",
        experiment["name"]
    )

    print("=" * 70)

    evidence = experiment["evidence"]

    answers = experiment["answers"]

    texts = [evidence] + [
        item["text"]
        for item in answers
    ]

    start = time.perf_counter()

    embeddings = engine.embed_documents(
        texts
    )

    elapsed = (
        time.perf_counter() - start
    )

    evidence_vector = embeddings[0]

    results = []

    for index, item in enumerate(
        answers,
        start=1
    ):

        similarity = cosine_similarity(
            evidence_vector,
            embeddings[index]
        )

        results.append({

            "answer": item["text"],

            "label": item["label"],

            "similarity": similarity

        })

    results.sort(
        key=lambda item: item["similarity"],
        reverse=True
    )

    print("\nEvidence:")

    print(evidence)

    for rank, result in enumerate(
        results,
        start=1
    ):

        print("\nRank:", rank)

        print(
            "Answer:",
            result["answer"]
        )

        print(
            "Ground truth:",
            result["label"]
        )

        print(
            "Cosine similarity:",
            f"{result['similarity']:.6f}"
        )

        print("-" * 70)

    print(
        "\nEmbedding latency:",
        f"{elapsed:.4f}s"
    )

    return results


def main():

    print("=" * 70)

    print(
        "SEMANTIC SIMILARITY VS FACTUAL CORRECTNESS"
    )

    print("=" * 70)

    engine = EmbeddingEngine(
        model_name=MODEL_NAME
    )

    all_results = []

    for experiment in EXPERIMENTS:

        results = run_experiment(
            engine,
            experiment
        )

        all_results.extend(results)

    print("\n" + "=" * 70)

    print("SIMILARITY THRESHOLD ANALYSIS")

    print("=" * 70)

    thresholds = [
        0.50,
        0.60,
        0.70,
        0.80,
        0.90,
        0.95
    ]

    print(
        f"{'Threshold':>12}"
        f"{'TP':>6}"
        f"{'TN':>6}"
        f"{'FP':>6}"
        f"{'FN':>6}"
        f"{'Accuracy':>12}"
    )

    for threshold in thresholds:

        tp = 0
        tn = 0
        fp = 0
        fn = 0

        for result in all_results:

            # Only fully supported answers
            # are considered acceptable.

            actual = (
                result["label"] == "SUPPORTED"
            )

            predicted = (
                result["similarity"] >= threshold
            )

            if actual and predicted:
                tp += 1

            elif not actual and not predicted:
                tn += 1

            elif not actual and predicted:
                fp += 1

            else:
                fn += 1

        accuracy = (
            (tp + tn)
            / len(all_results)
        )

        print(
            f"{threshold:>12.2f}"
            f"{tp:>6}"
            f"{tn:>6}"
            f"{fp:>6}"
            f"{fn:>6}"
            f"{accuracy:>12.4f}"
        )

    print("\nTotal answers:", len(all_results))

    print("\nEXPERIMENT COMPLETE!")


if __name__ == "__main__":

    main()
