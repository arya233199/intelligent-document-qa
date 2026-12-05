import time
import unittest

from relational_numerical_validator import (
    RelationalNumericalValidator
)

class TestRelationalNumericalValidator(
    unittest.TestCase
):

    def setUp(self):

        self.validator = (
            RelationalNumericalValidator()
        )

        self.satellite_evidence = (
            "Built a multimodal CNN achieving "
            "93.12% accuracy on the German test "
            "set versus an 88.94% RGB baseline."
        )

        self.defect_evidence = (
            "Logged 50+ defects and worked "
            "with developers to verify fixes."
        )

        self.test_evidence = (
            "Executed 100+ functional test cases "
            "and logged 50+ defects."
        )

    def check_status(
        self,
        answer,
        evidence,
        expected
    ):

        result = self.validator.validate(
            answer,
            evidence
        )

        self.assertEqual(
            result["status"],
            expected
        )

    def test_correct_fusion_accuracy(self):

        self.check_status(
            "The multimodal CNN achieved 93.12%.",
            self.satellite_evidence,
            "supported"
        )

    def test_correct_rgb_accuracy(self):

        self.check_status(
            "The RGB baseline achieved 88.94%.",
            self.satellite_evidence,
            "supported"
        )

    def test_swapped_rgb_accuracy(self):

        self.check_status(
            "The RGB baseline achieved 93.12%.",
            self.satellite_evidence,
            "contradicted"
        )

    def test_swapped_fusion_accuracy(self):

        self.check_status(
            "The multimodal CNN achieved 88.94%.",
            self.satellite_evidence,
            "contradicted"
        )

    def test_invented_accuracy(self):

        self.check_status(
            "The multimodal CNN achieved 98.12%.",
            self.satellite_evidence,
            "contradicted"
        )

    def test_fusion_alias(self):

        self.check_status(
            "The fusion model achieved 93.12%.",
            self.satellite_evidence,
            "supported"
        )

    def test_accuracy_wording(self):

        self.check_status(
            "The RGB baseline accuracy was 88.94%.",
            self.satellite_evidence,
            "supported"
        )

    def test_multiple_correct_values(self):

        self.check_status(
            "The multimodal CNN achieved 93.12% "
            "versus an 88.94% RGB baseline.",
            self.satellite_evidence,
            "supported"
        )

    def test_multiple_swapped_values(self):

        self.check_status(
            "The multimodal CNN achieved 88.94% "
            "versus a 93.12% RGB baseline.",
            self.satellite_evidence,
            "contradicted"
        )

    def test_correct_defect_count(self):

        self.check_status(
            "The candidate logged 50+ defects.",
            self.defect_evidence,
            "supported"
        )

    def test_unknown_exact_defect_count(self):

        self.check_status(
            "The candidate logged 500 defects.",
            self.defect_evidence,
            "unknown"
        )

    def test_impossible_defect_count(self):

        self.check_status(
            "The candidate logged 20 defects.",
            self.defect_evidence,
            "contradicted"
        )

    def test_weaker_lower_bound(self):

        self.check_status(
            "The candidate logged 40+ defects.",
            self.defect_evidence,
            "supported"
        )

    def test_stronger_lower_bound(self):

        self.check_status(
            "The candidate logged 100+ defects.",
            self.defect_evidence,
            "unknown"
        )

    def test_correct_test_count(self):

        self.check_status(
            "The candidate executed 100+ tests.",
            self.test_evidence,
            "supported"
        )

    def test_wrong_count_relationship(self):

        self.check_status(
            "The candidate logged 100+ defects.",
            self.test_evidence,
            "unknown"
        )

    def test_exact_count_contradiction(self):

        self.check_status(
            "The candidate logged 100 defects.",
            "The candidate logged 50 defects.",
            "contradicted"
        )

    def test_exact_supports_lower_bound(self):

        self.check_status(
            "The candidate logged 50+ defects.",
            "The candidate logged 75 defects.",
            "supported"
        )

    def test_decimal_normalisation(self):

        self.check_status(
            "The RGB baseline achieved 88.940%.",
            self.satellite_evidence,
            "supported"
        )

    def test_unrelated_evidence(self):

        self.check_status(
            "The RGB baseline achieved 88.94%.",
            self.defect_evidence,
            "unknown"
        )

    def test_non_numerical_answer(self):

        self.check_status(
            "The candidate knows Python.",
            self.satellite_evidence,
            "not_applicable"
        )

    def test_negation(self):

        self.check_status(
            "The RGB baseline did not achieve 88.94%.",
            self.satellite_evidence,
            "not_applicable"
        )

    def test_uncertainty(self):

        self.check_status(
            "The RGB baseline possibly achieved 88.94%.",
            self.satellite_evidence,
            "not_applicable"
        )

    def test_conflicting_evidence(self):

        evidence = [
            {
                "evidence_id": "source_1",
                "text": (
                    "The RGB baseline achieved 88.94%."
                )
            },
            {
                "evidence_id": "source_2",
                "text": (
                    "The RGB baseline achieved 93.12%."
                )
            }
        ]

        self.check_status(
            "The RGB baseline achieved 88.94%.",
            evidence,
            "conflicting_evidence"
        )

    def test_evidence_provenance(self):

        evidence = [
            {
                "evidence_id": "window_cv.pdf_p1_c11",
                "chunk_ids": [
                    "cv.pdf_p1_c10",
                    "cv.pdf_p1_c11"
                ],
                "text": self.satellite_evidence
            }
        ]

        result = self.validator.validate(
            "The RGB baseline achieved 88.94%.",
            evidence
        )

        support = result["decisions"][0][
            "supporting_evidence"
        ][0]

        self.assertEqual(
            support["evidence_id"],
            "window_cv.pdf_p1_c11"
        )

        self.assertIn(
            "cv.pdf_p1_c11",
            support["chunk_ids"]
        )

def performance_benchmark():

    validator = RelationalNumericalValidator()

    evidence = (
        "Built a multimodal CNN achieving "
        "93.12% accuracy on the German test "
        "set versus an 88.94% RGB baseline."
    )

    answer = (
        "The RGB baseline achieved 88.94%."
    )

    iterations = 1000

    # Warm up regular expression caches.

    validator.validate(answer, evidence)

    start = time.perf_counter()

    for _ in range(iterations):

        validator.validate(answer, evidence)

    elapsed = time.perf_counter() - start

    print("\n" + "=" * 60)
    print("PERFORMANCE BENCHMARK")
    print("=" * 60)

    print("Iterations:", iterations)

    print(
        "Total time:",
        f"{elapsed:.6f} seconds"
    )

    print(
        "Mean validation latency:",
        f"{elapsed / iterations * 1000:.6f} ms"
    )

    print(
        "Validations per second:",
        f"{iterations / elapsed:.2f}"
    )

if __name__ == "__main__":

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        TestRelationalNumericalValidator
    )

    runner = unittest.TextTestRunner(
        verbosity=2
    )

    result = runner.run(suite)

    if result.wasSuccessful():

        performance_benchmark()

    else:

        raise SystemExit(1)