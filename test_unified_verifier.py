import unittest

from unified_verifier import UnifiedVerifier


class FakeNLIEngine:

    def __init__(self, mode="neutral"):

        self.mode = mode

        self.calls = 0

        self.total_pairs = 0

    def predict_batch(self, pairs):

        self.calls += 1

        self.total_pairs += len(pairs)

        results = []

        for premise, hypothesis in pairs:

            scores = {
                "entailment": 0.025,
                "neutral": 0.025,
                "contradiction": 0.025
            }

            scores[self.mode] = 0.95

            results.append({
                "premise": premise,
                "hypothesis": hypothesis,
                "label": self.mode,
                "confidence": 0.95,
                **scores
            })

        return results


class TestUnifiedVerifier(unittest.TestCase):

    def setUp(self):

        self.engine = FakeNLIEngine()

        self.verifier = UnifiedVerifier(
            nli_engine=self.engine
        )

        self.question = (
            "What programming languages "
            "does the candidate know?"
        )

        self.evidence = [
            {
                "evidence_id": "skills_1",
                "text": (
                    "Programming: Python, Java, "
                    "JavaScript, SQL, REST APIs. "
                    "Cloud & DevOps: Docker, Kubernetes."
                ),
                "chunk_ids": ["cv.pdf_p1_c2"]
            }
        ]

    def validate(self, answer):

        return self.verifier.validate(
            self.question,
            answer,
            self.evidence
        )

    def test_correct_language_list(self):

        result = self.validate(
            "The candidate knows Python, "
            "Java, JavaScript and SQL."
        )

        self.assertTrue(result["valid"])

        self.assertEqual(
            result["status"],
            "validated"
        )

    def test_structured_evidence_avoids_nli(self):

        result = self.validate(
            "The candidate knows Python and Java."
        )

        self.assertEqual(
            result["nli_pairs"],
            0
        )

        self.assertEqual(
            self.engine.calls,
            0
        )

    def test_category_error_repair(self):

        result = self.validate(
            "The candidate knows Python, "
            "Java and Docker."
        )

        self.assertEqual(
            result["status"],
            "repaired"
        )

        self.assertEqual(
            result["answer"],
            "Python and Java."
        )

    def test_unsupported_entity_repair(self):

        result = self.validate(
            "The candidate knows Python, "
            "Java and Rust."
        )

        self.assertTrue(result["valid"])

        self.assertEqual(
            result["answer"],
            "Python and Java."
        )

    def test_multiple_errors_repaired(self):

        result = self.validate(
            "The candidate knows Python, Java, "
            "JavaScript, SQL, Docker and Rust."
        )

        self.assertEqual(
            result["answer"],
            "Python, Java, JavaScript and SQL."
        )

    def test_repair_revalidation(self):

        result = self.validate(
            "The candidate knows Python and Docker."
        )

        self.assertTrue(result["valid"])

        self.assertTrue(
            result["repair"]["revalidation"][0][
                "supported"
            ]
        )

    def test_all_claims_rejected(self):

        result = self.validate(
            "The candidate knows Docker and Rust."
        )

        self.assertFalse(result["valid"])

        self.assertEqual(
            result["status"],
            "rejected"
        )

    def test_minimum_retained_ratio(self):

        result = self.validate(
            "The candidate knows Python, "
            "Docker, Rust and Kotlin."
        )

        self.assertFalse(result["valid"])

        self.assertEqual(
            result["repair"]["retained_ratio"],
            0.25
        )

    def test_no_evidence(self):

        result = self.verifier.validate(
            self.question,
            "The candidate knows Python.",
            []
        )

        self.assertFalse(result["valid"])

    def test_exact_abstention(self):

        result = self.validate(
            "Not stated."
        )

        self.assertEqual(
            result["status"],
            "abstention_review_required"
        )

        self.assertFalse(result["valid"])

    def test_mixed_abstention(self):

        result = self.validate(
            "The candidate knows Python. "
            "The document does not mention "
            "other languages."
        )

        self.assertEqual(
            result["status"],
            "abstention_review_required"
        )

    def test_negation_not_repaired(self):

        result = self.validate(
            "The candidate knows Python "
            "but does not know Rust."
        )

        self.assertFalse(result["valid"])

        self.assertFalse(
            result["repair"]["repaired"]
        )

    def test_numerical_contradiction(self):

        evidence = [
            {
                "evidence_id": "satellite_1",
                "text": (
                    "The multimodal CNN achieved "
                    "93.12% versus an 88.94% "
                    "RGB baseline."
                )
            }
        ]

        result = self.verifier.validate(
            "What was the RGB baseline accuracy?",
            "The RGB baseline achieved 93.12%.",
            evidence
        )

        self.assertFalse(result["valid"])

        self.assertEqual(
            result["claim_results"][0]["status"],
            "contradicted"
        )

        self.assertEqual(
            result["nli_pairs"],
            0
        )

    def test_unknown_numerical_relationship(self):

        result = self.verifier.validate(
            "How many defects were logged?",
            "The candidate logged 500 defects.",
            [
                {
                    "evidence_id": "internship_1",
                    "text": "Logged 50+ defects."
                }
            ]
        )

        self.assertFalse(result["valid"])

        self.assertEqual(
            result["claim_results"][0]["status"],
            "unknown"
        )

    def test_nli_supported_statement(self):

        engine = FakeNLIEngine(
            mode="entailment"
        )

        verifier = UnifiedVerifier(engine)

        result = verifier.validate(
            "Which university did the candidate attend?",
            "The candidate attended TU Dublin.",
            [
                {
                    "evidence_id": "education_1",
                    "text": (
                        "The candidate studied at TU Dublin."
                    )
                }
            ]
        )

        self.assertTrue(result["valid"])

        self.assertEqual(
            result["nli_pairs"],
            1
        )

    def test_nli_neutral_statement(self):

        result = self.verifier.validate(
            "Which university did the candidate attend?",
            "The candidate attended TU Dublin.",
            [
                {
                    "evidence_id": "education_1",
                    "text": (
                        "The candidate studied at TU Dublin."
                    )
                }
            ]
        )

        self.assertFalse(result["valid"])

        self.assertEqual(
            result["claim_results"][0]["status"],
            "unknown"
        )

    def test_nli_contradicted_statement(self):

        engine = FakeNLIEngine(
            mode="contradiction"
        )

        verifier = UnifiedVerifier(engine)

        result = verifier.validate(
            "Which university did the candidate attend?",
            "The candidate attended TU Dublin.",
            [
                {
                    "evidence_id": "education_1",
                    "text": (
                        "The candidate did not attend TU Dublin."
                    )
                }
            ]
        )

        self.assertFalse(result["valid"])

        self.assertEqual(
            result["claim_results"][0]["status"],
            "contradicted"
        )

    def test_evidence_selection_limit(self):

        evidence = [
            {
                "evidence_id": f"unit_{i}",
                "text": f"Python evidence number {i}."
            }
            for i in range(10)
        ]

        selected = self.verifier.verifier.select_evidence(
            {"text": "The candidate knows Python."},
            evidence
        )

        self.assertEqual(
            len(selected),
            5
        )

    def test_duplicate_evidence_removed(self):

        evidence = [
            {
                "evidence_id": f"unit_{i}",
                "text": "The candidate knows Python."
            }
            for i in range(5)
        ]

        selected = self.verifier.verifier.select_evidence(
            {"text": "The candidate knows Python."},
            evidence
        )

        self.assertEqual(
            len(selected),
            1
        )

    def test_performance_metadata(self):

        result = self.validate(
            "The candidate knows Python."
        )

        self.assertGreaterEqual(
            result["validation_seconds"],
            0
        )

        self.assertEqual(
            result["supported_claims"],
            1
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)