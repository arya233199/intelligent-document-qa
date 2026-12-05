import unittest

from abstention_detector import AbstentionDetector
from numerical_validator import NumericalValidator
from category_validator import CategoryValidator
from semantic_validator import SemanticValidator


class FakeNLIEngine:

    def __init__(
        self,
        label="entailment",
        entailment=0.95
    ):
        self.label = label
        self.entailment = entailment
        self.calls = 0

    def predict(self, premise, hypothesis):
        self.calls += 1

        return {
            "label": self.label,
            "entailment": self.entailment,
            "premise": premise,
            "hypothesis": hypothesis
        }


class TestSemanticValidator(unittest.TestCase):

    def setUp(self):
        self.fake_nli = FakeNLIEngine()

        self.validator = SemanticValidator(
            nli_engine=self.fake_nli
        )

        self.evidence = (
            "Programming languages: "
            "Python, Java, JavaScript and SQL. "
            "Tools: Docker and Kubernetes. "
            "Concepts: REST APIs and "
            "Object-Oriented Programming."
        )

        self.question = (
            "Which programming languages "
            "does the candidate know?"
        )

    def test_exact_abstention(self):
        detector = AbstentionDetector()

        result = detector.detect("Not stated.")

        self.assertTrue(result["abstained"])

    def test_verbose_abstention(self):
        detector = AbstentionDetector()

        result = detector.detect(
            "The context provided does not "
            "mention any medical schools."
        )

        self.assertTrue(result["possible_abstention"])

    def test_normal_answer(self):
        detector = AbstentionDetector()

        result = detector.detect(
            "The candidate knows Python."
        )

        self.assertFalse(result["possible_abstention"])

    def test_correct_number(self):
        validator = NumericalValidator()

        result = validator.validate(
            "93.12%",
            "The accuracy was 93.12%."
        )

        self.assertTrue(result["valid"])

    def test_incorrect_number(self):
        validator = NumericalValidator()

        result = validator.validate(
            "98.12%",
            "The accuracy was 93.12%."
        )

        self.assertFalse(result["valid"])

    def test_number_formatting(self):
        validator = NumericalValidator()

        result = validator.validate(
            "1000",
            "The dataset contained 1,000 images."
        )

        self.assertTrue(result["valid"])

    def test_percentage_unit(self):
        validator = NumericalValidator()

        result = validator.validate(
            "93.12%",
            "The value was 93.12."
        )

        self.assertFalse(result["valid"])

    def test_correct_category(self):
        result = self.validator.validate(
            self.question,
            "Python, Java, JavaScript and SQL.",
            self.evidence
        )

        self.assertTrue(result["valid"])

    def test_docker_category_error(self):
        result = self.validator.validate(
            self.question,
            "Python, Java and Docker.",
            self.evidence
        )

        self.assertFalse(result["valid"])
        self.assertEqual(self.fake_nli.calls, 0)

    def test_rest_api_category_error(self):
        result = self.validator.validate(
            self.question,
            "Python, Java and REST APIs.",
            self.evidence
        )

        self.assertFalse(result["valid"])

    def test_unsupported_language(self):
        result = self.validator.validate(
            self.question,
            "Python and Rust.",
            self.evidence
        )

        self.assertFalse(result["valid"])

    def test_category_not_applicable(self):
        validator = CategoryValidator()

        result = validator.validate(
            "Which university did they attend?",
            "Technological University Dublin.",
            "The candidate studied at "
            "Technological University Dublin."
        )

        self.assertFalse(result["applicable"])

    def test_nli_acceptance(self):
        result = self.validator.validate(
            "What is the highest qualification?",
            "The candidate has a master's degree.",
            "The candidate completed an MSc."
        )

        self.assertTrue(result["valid"])
        self.assertTrue(result["nli_called"])

    def test_nli_rejection(self):
        engine = FakeNLIEngine(
            label="neutral",
            entailment=0.10
        )

        validator = SemanticValidator(nli_engine=engine)

        result = validator.validate(
            "What is the highest qualification?",
            "The candidate has a PhD.",
            "The candidate completed an MSc."
        )

        self.assertFalse(result["valid"])

    def test_low_entailment(self):
        engine = FakeNLIEngine(entailment=0.60)

        validator = SemanticValidator(nli_engine=engine)

        result = validator.validate(
            "Question",
            "Answer",
            "Evidence"
        )

        self.assertFalse(result["valid"])

    def test_numerical_fail_fast(self):
        result = self.validator.validate(
            "What accuracy was achieved?",
            "98.12%",
            "The accuracy was 93.12%."
        )

        self.assertFalse(result["valid"])
        self.assertFalse(result["nli_called"])

    def test_abstention_not_verified(self):
        result = self.validator.validate(
            self.question,
            "Not stated.",
            self.evidence
        )

        self.assertTrue(result["abstained"])
        self.assertFalse(result["valid"])
        self.assertFalse(result["nli_called"])

    def test_empty_answer(self):
        with self.assertRaises(ValueError):
            self.validator.validate(
                "Question",
                "",
                "Evidence"
            )

    def test_longest_entity_priority(self):
        validator = CategoryValidator()

        entities = validator.extract_entities(
            "SQL Server and JavaScript"
        )

        names = [
            item["entity"]
            for item in entities
        ]

        self.assertEqual(
            names,
            ["sql server", "javascript"]
        )

    def test_special_language_names(self):
        validator = CategoryValidator()

        entities = validator.extract_entities(
            "C, C++ and C#"
        )

        names = [
            item["entity"]
            for item in entities
        ]

        self.assertEqual(
            names,
            ["c", "c++", "c#"]
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)