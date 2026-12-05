from abstention_detector import AbstentionDetector
from numerical_validator import NumericalValidator
from category_validator import CategoryValidator
from nli_engine import NLIEngine


class SemanticValidator:

    def __init__(
        self,
        nli_engine=None,
        entailment_threshold=0.80
    ):
        if not 0 <= entailment_threshold <= 1:
            raise ValueError("Invalid entailment threshold.")

        self.entailment_threshold = entailment_threshold

        self.abstention_detector = AbstentionDetector()
        self.numerical_validator = NumericalValidator()
        self.category_validator = CategoryValidator()

        self.nli_engine = (
            nli_engine
            if nli_engine is not None
            else NLIEngine()
        )

    def build_hypothesis(self, question, answer):
        category = self.category_validator.detect_category(
            question
        )

        answer = answer.strip()

        if (
            category == "programming_languages"
            and len(answer.split()) <= 30
            and not answer.lower().startswith(
                ("the candidate", "programming languages")
            )
        ):
            return (
                "The candidate's programming "
                "languages include: " + answer
            )

        return answer

    def validate(self, question, answer, evidence):
        for name, value in [
            ("Question", question),
            ("Answer", answer),
            ("Evidence", evidence)
        ]:
            if not isinstance(value, str):
                raise TypeError(f"{name} must be a string.")

            if not value.strip():
                raise ValueError(f"{name} cannot be empty.")

        abstention = self.abstention_detector.detect(answer)

        result = {
            "question": question,
            "answer": answer,
            "valid": False,
            "abstained": False,
            "status": None,
            "issues": [],
            "abstention": abstention,
            "numerical": None,
            "category": None,
            "nli": None,
            "nli_called": False
        }

        if abstention["abstained"]:
            result["abstained"] = True
            result["status"] = "abstention_unverified"

            result["issues"].append(
                "Answerability has not been verified."
            )

            return result

        if abstention["possible_abstention"]:
            result["status"] = "abstention_review_required"

            result["issues"].append(
                "Possible abstention detected."
            )

            return result

        numerical = self.numerical_validator.validate(
            answer,
            evidence
        )

        result["numerical"] = numerical

        category = self.category_validator.validate(
            question,
            answer,
            evidence
        )

        result["category"] = category

        result["issues"].extend(numerical["issues"])
        result["issues"].extend(category["issues"])

        # Fail fast before expensive inference.
        if result["issues"]:
            result["status"] = "rule_validation_failed"
            return result

        hypothesis = self.build_hypothesis(
            question,
            answer
        )

        prediction = self.nli_engine.predict(
            premise=evidence,
            hypothesis=hypothesis
        )

        result["nli"] = prediction
        result["nli_called"] = True

        accepted = (
            prediction["label"] == "entailment"
            and prediction["entailment"]
            >= self.entailment_threshold
        )

        if not accepted:
            result["status"] = "nli_validation_failed"

            result["issues"].append(
                "Insufficient entailment: "
                f"{prediction['entailment']:.4f}; "
                f"predicted class: {prediction['label']}."
            )

            return result

        result["valid"] = True
        result["status"] = "validated"

        return result