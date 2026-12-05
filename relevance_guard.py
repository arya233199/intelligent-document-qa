
import math


class RelevanceGuard:

    def __init__(
        self,
        threshold,
        score_field="reranker_score"
    ):

        if not math.isfinite(threshold):

            raise ValueError(
                "Threshold must be finite."
            )

        self.threshold = float(threshold)

        self.score_field = score_field


    def evaluate(self, chunks):

        if not chunks:

            return {
                "accepted": False,
                "top_score": None,
                "threshold": self.threshold,
                "reason": "No candidates retrieved.",
                "chunks": []
            }

        scores = []

        for chunk in chunks:

            score = chunk.get(
                self.score_field
            )

            if score is None:

                raise ValueError(
                    f"Missing score: "
                    f"{self.score_field}"
                )

            score = float(score)

            if not math.isfinite(score):

                raise ValueError(
                    "Invalid relevance score."
                )

            scores.append(score)

        top_score = max(scores)

        accepted = (
            top_score >= self.threshold
        )

        if accepted:

            return {
                "accepted": True,
                "top_score": top_score,
                "threshold": self.threshold,
                "reason": None,
                "chunks": list(chunks)
            }

        return {
            "accepted": False,
            "top_score": top_score,
            "threshold": self.threshold,
            "reason": (
                "Relevance score below threshold."
            ),
            "chunks": []
        }
