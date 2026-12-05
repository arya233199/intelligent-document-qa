import unittest

from claim_extractor import ClaimExtractor


class TestClaimExtractor(unittest.TestCase):

    def setUp(self):

        self.extractor = ClaimExtractor()

        self.question = (
            "What programming languages "
            "does the candidate know?"
        )

    def extract(self, answer):

        return self.extractor.extract(
            self.question,
            answer
        )

    def test_programming_question(self):

        result = self.extract(
            "The candidate knows Python."
        )

        self.assertEqual(
            result["question_type"],
            "programming_languages"
        )

    def test_database_question(self):

        result = self.extractor.extract(
            "Which database was used?",
            "PostgreSQL with pgvector."
        )

        self.assertEqual(
            result["question_type"],
            "database"
        )

    def test_numerical_question(self):

        result = self.extractor.extract(
            "How many defects were logged?",
            "50+ defects."
        )

        self.assertEqual(
            result["question_type"],
            "numerical"
        )

    def test_education_question(self):

        result = self.extractor.extract(
            "What is the highest qualification?",
            "M.Sc. Computer Science."
        )

        self.assertEqual(
            result["question_type"],
            "education"
        )

    def test_organisation_question(self):

        result = self.extractor.extract(
            "Which company employed the candidate?",
            "Tristha Global."
        )

        self.assertEqual(
            result["question_type"],
            "organisation"
        )

    def test_single_language(self):

        result = self.extract(
            "The candidate knows Python."
        )

        self.assertEqual(
            result["claim_count"],
            1
        )

        self.assertEqual(
            result["claims"][0]["entity"],
            "Python"
        )

    def test_multiple_languages(self):

        result = self.extract(
            "The candidate knows Python, "
            "Java, JavaScript and SQL."
        )

        self.assertEqual(
            result["claim_count"],
            4
        )

    def test_oxford_comma(self):

        result = self.extract(
            "The candidate knows Python, "
            "Java, and SQL."
        )

        self.assertEqual(
            result["claim_count"],
            3
        )

    def test_language_label(self):

        result = self.extract(
            "Programming languages: "
            "Python, Java and SQL."
        )

        self.assertEqual(
            result["claim_count"],
            3
        )

    def test_special_languages(self):

        result = self.extract(
            "The candidate knows C++, C# and Python."
        )

        entities = [
            claim["entity"]
            for claim in result["claims"]
        ]

        self.assertEqual(
            entities,
            ["C++", "C#", "Python"]
        )

    def test_unknown_language_preserved(self):

        result = self.extract(
            "The candidate knows Python and Rust."
        )

        self.assertEqual(
            result["claims"][1]["entity"],
            "Rust"
        )

    def test_category_error_preserved(self):

        result = self.extract(
            "The candidate knows Python and Docker."
        )

        self.assertEqual(
            result["claims"][1]["entity"],
            "Docker"
        )

    def test_duplicate_claims(self):

        result = self.extract(
            "The candidate knows Python, "
            "Python and Java."
        )

        self.assertEqual(
            result["claim_count"],
            2
        )

    def test_negation_preserved(self):

        answer = (
            "The candidate knows Python "
            "but does not know Rust."
        )

        result = self.extract(answer)

        self.assertEqual(
            result["claim_count"],
            1
        )

        self.assertEqual(
            result["claims"][0]["text"],
            answer
        )

    def test_uncertainty_preserved(self):

        answer = (
            "The candidate knows Python "
            "and possibly Rust."
        )

        result = self.extract(answer)

        self.assertEqual(
            result["claims"][0]["text"],
            answer
        )

    def test_numerical_relationship_preserved(self):

        answer = (
            "The multimodal CNN achieved 93.12% "
            "versus an 88.94% RGB baseline."
        )

        result = self.extractor.extract(
            "What accuracy did the model achieve?",
            answer
        )

        self.assertEqual(
            result["claims"][0]["text"],
            answer
        )

    def test_abstention(self):

        result = self.extract(
            "Not stated."
        )

        self.assertTrue(
            result["abstained"]
        )

        self.assertEqual(
            result["claim_count"],
            0
        )

    def test_mixed_abstention(self):

        result = self.extract(
            "The candidate knows Python. "
            "The document does not mention "
            "other languages."
        )

        self.assertTrue(
            result["requires_review"]
        )

    def test_claim_identifiers(self):

        result = self.extract(
            "The candidate knows Python and Java."
        )

        identifiers = [
            claim["claim_id"]
            for claim in result["claims"]
        ]

        self.assertEqual(
            identifiers,
            ["claim_1", "claim_2"]
        )

    def test_empty_answer(self):

        with self.assertRaises(ValueError):

            self.extract("")


if __name__ == "__main__":

    unittest.main(verbosity=2)