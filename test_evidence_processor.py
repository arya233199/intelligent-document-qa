import unittest

from evidence_cleaner import EvidenceCleaner
from evidence_segmenter import EvidenceSegmenter
from evidence_processor import EvidenceProcessor


def make_chunk(
    index,
    text,
    source="cv.pdf",
    page=1
):

    return {
        "chunk_id": (
            f"{source}_p{page}_c{index}"
        ),
        "source": source,
        "page_number": page,
        "text": text
    }


class TestEvidenceCleaner(unittest.TestCase):

    def test_whitespace(self):

        result = EvidenceCleaner.clean(
            "Python   and\tSQL"
        )

        self.assertEqual(
            result,
            "Python and SQL"
        )

    def test_line_breaks(self):

        result = EvidenceCleaner.clean(
            "Python\r\nSQL"
        )

        self.assertEqual(
            result,
            "Python\nSQL"
        )

    def test_flatten(self):

        result = EvidenceCleaner.flatten(
            "Python\n\nSQL"
        )

        self.assertEqual(
            result,
            "Python SQL"
        )

    def test_decimal_preservation(self):

        self.assertEqual(
            EvidenceCleaner.clean("93.12%"),
            "93.12%"
        )

    def test_plus_preservation(self):

        self.assertEqual(
            EvidenceCleaner.clean("50+ defects"),
            "50+ defects"
        )

    def test_programming_languages(self):

        self.assertEqual(
            EvidenceCleaner.clean("C++ and C#"),
            "C++ and C#"
        )

    def test_negation_preservation(self):

        text = "Did not use Python."

        self.assertEqual(
            EvidenceCleaner.clean(text),
            text
        )

    def test_original_text_preserved(self):

        chunk = make_chunk(
            1,
            "Python   SQL"
        )

        result = EvidenceCleaner.clean_chunk(
            chunk
        )

        self.assertEqual(
            result["original_text"],
            "Python   SQL"
        )

        self.assertEqual(
            result["text"],
            "Python SQL"
        )

    def test_invalid_input(self):

        with self.assertRaises(TypeError):

            EvidenceCleaner.clean(None)


class TestEvidenceSegmenter(unittest.TestCase):

    def setUp(self):

        self.segmenter = EvidenceSegmenter()

    def test_bullet_segmentation(self):

        result = self.segmenter.segment(
            "• Developed Python applications."
            " • Tested REST APIs."
        )

        self.assertEqual(len(result), 2)

    def test_sentence_segmentation(self):

        result = self.segmenter.segment(
            "Developed Python applications. "
            "Tested REST APIs."
        )

        self.assertEqual(len(result), 2)

    def test_decimal_segmentation(self):

        result = self.segmenter.segment(
            "The model achieved 93.12% accuracy."
        )

        self.assertEqual(len(result), 1)

        self.assertIn(
            "93.12%",
            result[0]["text"]
        )

    def test_abbreviation(self):

        result = self.segmenter.segment(
            "M.Sc. Computer Science degree."
        )

        self.assertEqual(len(result), 1)

    def test_heading_detection(self):

        result = self.segmenter.segment(
            "Education\n"
            "Completed a master's degree."
        )

        self.assertEqual(
            result[0]["kind"],
            "heading"
        )

        self.assertEqual(
            result[1]["heading"],
            "Education"
        )

    def test_role_heading(self):

        heading = (
            "Test Engineer Intern – "
            "Tristha Global 2024"
        )

        result = self.segmenter.segment(
            heading + "\n"
            "Logged 50+ defects."
        )

        self.assertEqual(
            result[1]["heading"],
            heading
        )

    def test_empty_text(self):

        self.assertEqual(
            self.segmenter.segment(""),
            []
        )


class TestEvidenceProcessor(unittest.TestCase):

    def setUp(self):

        self.processor = EvidenceProcessor()

        self.chunks = [
            make_chunk(
                1,
                "Developed Python applications "
                "using REST APIs"
            ),
            make_chunk(
                2,
                "using REST APIs and SQL databases."
            ),
            make_chunk(
                3,
                "and SQL databases. "
                "Logged 50+ defects."
            )
        ]

    def test_overlap_merging(self):

        result = (
            self.processor.merge_overlapping_text(
                "Python and Java",
                "and Java and SQL"
            )
        )

        self.assertEqual(
            result,
            "Python and Java and SQL"
        )

    def test_window_reconstruction(self):

        result = self.processor.process(
            [self.chunks[1]],
            self.chunks
        )

        window = result["windows"][0]

        self.assertEqual(
            len(window["chunk_ids"]),
            3
        )

        self.assertEqual(
            window["text"],
            "Developed Python applications "
            "using REST APIs and SQL databases. "
            "Logged 50+ defects."
        )

    def test_provenance(self):

        result = self.processor.process(
            [self.chunks[0]]
        )

        unit = result["chunks"][0]

        self.assertEqual(
            unit["provenance"][0]["document"],
            "cv.pdf"
        )

        self.assertEqual(
            unit["provenance"][0]["page_number"],
            1
        )

    def test_deduplication(self):

        chunks = [
            make_chunk(
                1,
                "Logged 50+ defects."
            ),
            make_chunk(
                2,
                "Logged 50+ defects."
            )
        ]

        result = self.processor.process(chunks)

        self.assertEqual(
            len(result["all_units"]),
            1
        )

        self.assertEqual(
            len(
                result["all_units"][0]["chunk_ids"]
            ),
            2
        )

    def test_cross_document_isolation(self):

        chunks = [
            make_chunk(
                1,
                "Python programming experience."
            ),
            make_chunk(
                2,
                "Unrelated document content.",
                source="other.pdf"
            )
        ]

        result = self.processor.process(
            [chunks[0]],
            chunks
        )

        self.assertEqual(
            len(
                result["windows"][0]["chunk_ids"]
            ),
            1
        )

    def test_cross_page_isolation(self):

        chunks = [
            make_chunk(
                1,
                "First page content.",
                page=1
            ),
            make_chunk(
                2,
                "Second page content.",
                page=2
            )
        ]

        result = self.processor.process(
            [chunks[0]],
            chunks
        )

        self.assertEqual(
            len(
                result["windows"][0]["chunk_ids"]
            ),
            1
        )

    def test_missing_chunk_gap(self):

        processor = EvidenceProcessor(
            window_radius=2
        )

        chunks = [
            make_chunk(
                1,
                "First available chunk."
            ),
            make_chunk(
                3,
                "Third available chunk."
            )
        ]

        result = processor.process(
            [chunks[0]],
            chunks
        )

        self.assertEqual(
            len(
                result["windows"][0]["chunk_ids"]
            ),
            1
        )

    def test_contextualised_segment(self):

        chunk = make_chunk(
            1,
            "Education\n"
            "Completed a master's degree."
        )

        result = self.processor.process(
            [chunk]
        )

        contextualised = [
            unit
            for unit in result["segments"]
            if unit["kind"]
            == "contextualised_segment"
        ]

        self.assertEqual(
            len(contextualised),
            1
        )

        self.assertIn(
            "Education",
            contextualised[0]["text"]
        )

    def test_empty_chunks(self):

        result = self.processor.process([])

        self.assertEqual(
            result["all_units"],
            []
        )

        self.assertEqual(
            result["statistics"][
                "total_after_deduplication"
            ],
            0
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)