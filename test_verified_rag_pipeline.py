import unittest

from verified_rag_pipeline import VerifiedRAGPipeline
from output_validator import OutputValidator
from prompt_builder import PromptBuilder


class FakeLLM:

    def __init__(self, answers):
        self.answers = answers
        self.calls = 0
        self.prompts = []

    def generate(self, prompt, system_prompt=None):
        self.prompts.append(prompt)

        answer = self.answers[
            min(self.calls, len(self.answers) - 1)
        ]

        self.calls += 1

        return {
            "answer": answer,
            "input_tokens": 100,
            "output_tokens": 10,
            "generation_seconds": 0.5,
            "done_reason": "stop"
        }


class FakeSemanticValidator:

    def __init__(self):
        self.calls = 0

    def validate(self, question, answer, evidence):
        self.calls += 1

        if "docker" in answer.lower():
            return {
                "valid": False,
                "abstained": False,
                "status": "rule_validation_failed",
                "issues": [
                    "Docker belongs to tools."
                ],
                "nli_called": False
            }

        if answer.lower().strip(". ") == "not stated":
            return {
                "valid": False,
                "abstained": True,
                "status": "abstention_unverified",
                "issues": [
                    "Answerability has not been verified."
                ],
                "nli_called": False
            }

        return {
            "valid": True,
            "abstained": False,
            "status": "validated",
            "issues": [],
            "nli_called": True
        }


class TestVerifiedRAGPipeline(unittest.TestCase):

    def setUp(self):
        self.question = (
            "Which programming languages "
            "does the candidate know?"
        )

        self.context = (
            "Programming languages: "
            "Python, Java, JavaScript and SQL. "
            "Tools: Docker and Kubernetes."
        )

        self.builder = PromptBuilder()

        self.prompt_result = self.builder.build(
            self.question,
            self.context
        )

    def build_pipeline(self, answers, max_retries=1):
        # Initialise only the generation components.
        # Retrieval is intentionally excluded from
        # these isolated unit tests.

        pipeline = VerifiedRAGPipeline.__new__(
            VerifiedRAGPipeline
        )

        pipeline.llm_client = FakeLLM(answers)

        pipeline.output_validator = OutputValidator()

        pipeline.semantic_validator = (
            FakeSemanticValidator()
        )

        pipeline.max_retries = max_retries

        return pipeline

    def test_first_attempt_success(self):
        pipeline = self.build_pipeline([
            "Python, Java, JavaScript and SQL."
        ])

        result = pipeline.generate_with_validation(
            self.prompt_result
        )

        self.assertTrue(result["validation"]["valid"])

        self.assertEqual(
            result["generation_attempts"],
            1
        )

        self.assertEqual(result["retry_count"], 0)

    def test_category_error_retry(self):
        pipeline = self.build_pipeline([
            "Python, Java and Docker.",
            "Python, Java, JavaScript and SQL."
        ])

        result = pipeline.generate_with_validation(
            self.prompt_result
        )

        self.assertTrue(result["validation"]["valid"])

        self.assertEqual(
            result["generation_attempts"],
            2
        )

        self.assertEqual(result["retry_count"], 1)

    def test_retry_contains_feedback(self):
        pipeline = self.build_pipeline([
            "Python and Docker.",
            "Python, Java, JavaScript and SQL."
        ])

        pipeline.generate_with_validation(
            self.prompt_result
        )

        retry_prompt = pipeline.llm_client.prompts[1]

        self.assertIn(
            "Docker belongs to tools.",
            retry_prompt
        )

        self.assertIn(
            self.question,
            retry_prompt
        )

        self.assertIn(
            self.context,
            retry_prompt
        )

    def test_retry_limit(self):
        pipeline = self.build_pipeline([
            "Python and Docker.",
            "Java and Docker."
        ])

        result = pipeline.generate_with_validation(
            self.prompt_result
        )

        self.assertFalse(result["validation"]["valid"])

        self.assertEqual(
            result["generation_attempts"],
            2
        )

    def test_no_retry_configuration(self):
        pipeline = self.build_pipeline(
            ["Python and Docker."],
            max_retries=0
        )

        result = pipeline.generate_with_validation(
            self.prompt_result
        )

        self.assertFalse(result["validation"]["valid"])

        self.assertEqual(
            result["generation_attempts"],
            1
        )

    def test_validation_history(self):
        pipeline = self.build_pipeline([
            "Python and Docker.",
            "Python, Java, JavaScript and SQL."
        ])

        result = pipeline.generate_with_validation(
            self.prompt_result
        )

        history = result["validation_history"]

        self.assertEqual(len(history), 2)

        self.assertFalse(history[0]["accepted"])
        self.assertTrue(history[1]["accepted"])

    def test_token_accumulation(self):
        pipeline = self.build_pipeline([
            "Python and Docker.",
            "Python, Java, JavaScript and SQL."
        ])

        result = pipeline.generate_with_validation(
            self.prompt_result
        )

        self.assertEqual(
            result["input_tokens"],
            200
        )

        self.assertEqual(
            result["output_tokens"],
            20
        )

    def test_structural_failure_skips_semantic(self):
        pipeline = self.build_pipeline(
            [""],
            max_retries=0
        )

        result = pipeline.generate_with_validation(
            self.prompt_result
        )

        self.assertFalse(result["validation"]["valid"])

        self.assertEqual(
            pipeline.semantic_validator.calls,
            0
        )

    def test_abstention_retry(self):
        pipeline = self.build_pipeline([
            "Not stated.",
            "Python, Java, JavaScript and SQL."
        ])

        result = pipeline.generate_with_validation(
            self.prompt_result
        )

        self.assertTrue(result["validation"]["valid"])

        self.assertEqual(result["retry_count"], 1)

    def test_persistent_abstention(self):
        pipeline = self.build_pipeline([
            "Not stated.",
            "Not stated."
        ])

        result = pipeline.generate_with_validation(
            self.prompt_result
        )

        self.assertFalse(result["validation"]["valid"])

        self.assertEqual(
            result["generation_attempts"],
            2
        )

    def test_performance_metadata(self):
        pipeline = self.build_pipeline([
            "Python, Java, JavaScript and SQL."
        ])

        result = pipeline.generate_with_validation(
            self.prompt_result
        )

        self.assertGreaterEqual(
            result["validation_seconds"],
            0
        )

        self.assertGreaterEqual(
            result["request_seconds"],
            0
        )

        self.assertEqual(
            result["tokens_per_second"],
            20.0
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)