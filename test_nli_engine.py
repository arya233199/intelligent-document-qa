
import unittest

import numpy as np

from types import SimpleNamespace

from nli_engine import NLIEngine


class FakeNLIModel:

    def __init__(self, logits=None):

        self.model = SimpleNamespace(
            config=SimpleNamespace(
                id2label={
                    0: "contradiction",
                    1: "entailment",
                    2: "neutral"
                }
            )
        )

        self.logits = logits

        self.calls = 0


    def predict(self, pairs, **kwargs):

        self.calls += 1

        if self.logits is not None:

            return self.logits

        return np.array(
            [[0.0, 5.0, 0.0] for _ in pairs],
            dtype=np.float32
        )


class TestNLIEngine(unittest.TestCase):

    def setUp(self):

        self.fake_model = FakeNLIModel()

        self.engine = NLIEngine(
            model=self.fake_model
        )


    def test_entailment(self):

        result = self.engine.predict(
            "The candidate knows Python.",
            "The candidate can use Python."
        )

        self.assertEqual(
            result["label"],
            "entailment"
        )


    def test_contradiction(self):

        engine = NLIEngine(
            model=FakeNLIModel(
                [[5.0, 0.0, 0.0]]
            )
        )

        result = engine.predict(
            "The candidate knows Python.",
            "The candidate does not know Python."
        )

        self.assertEqual(
            result["label"],
            "contradiction"
        )


    def test_neutral(self):

        engine = NLIEngine(
            model=FakeNLIModel(
                [[0.0, 0.0, 5.0]]
            )
        )

        result = engine.predict(
            "The candidate knows Python.",
            "The candidate knows Rust."
        )

        self.assertEqual(
            result["label"],
            "neutral"
        )


    def test_probability_sum(self):

        result = self.engine.predict(
            "Evidence",
            "Claim"
        )

        total = (
            result["entailment"]
            + result["neutral"]
            + result["contradiction"]
        )

        self.assertAlmostEqual(
            total,
            1.0,
            places=6
        )


    def test_batch_processing(self):

        results = self.engine.predict_batch([
            ("Evidence A", "Claim A"),
            ("Evidence B", "Claim B"),
            ("Evidence C", "Claim C")
        ])

        self.assertEqual(len(results), 3)

        self.assertEqual(
            self.fake_model.calls,
            1
        )


    def test_empty_batch(self):

        results = self.engine.predict_batch([])

        self.assertEqual(results, [])

        self.assertEqual(
            self.fake_model.calls,
            0
        )


    def test_empty_premise(self):

        with self.assertRaises(ValueError):

            self.engine.predict(
                "",
                "Claim"
            )


    def test_empty_hypothesis(self):

        with self.assertRaises(ValueError):

            self.engine.predict(
                "Evidence",
                "   "
            )


    def test_invalid_text_type(self):

        with self.assertRaises(TypeError):

            self.engine.predict(
                123,
                "Claim"
            )


    def test_invalid_pair(self):

        with self.assertRaises(ValueError):

            self.engine.predict_batch([
                ("Evidence",)
            ])


    def test_invalid_output_shape(self):

        engine = NLIEngine(
            model=FakeNLIModel(
                [[1.0, 2.0]]
            )
        )

        with self.assertRaises(RuntimeError):

            engine.predict(
                "Evidence",
                "Claim"
            )


    def test_invalid_logits(self):

        engine = NLIEngine(
            model=FakeNLIModel(
                [[float("nan"), 1.0, 2.0]]
            )
        )

        with self.assertRaises(ValueError):

            engine.predict(
                "Evidence",
                "Claim"
            )


    def test_invalid_label_mapping(self):

        model = FakeNLIModel()

        model.model.config.id2label = {
            0: "LABEL_0",
            1: "LABEL_1",
            2: "LABEL_2"
        }

        with self.assertRaises(ValueError):

            NLIEngine(model=model)


    def test_invalid_batch_size(self):

        with self.assertRaises(ValueError):

            NLIEngine(
                batch_size=0,
                model=self.fake_model
            )


    def test_result_metadata(self):

        result = self.engine.predict(
            "Evidence",
            "Claim"
        )

        self.assertEqual(
            result["premise"],
            "Evidence"
        )

        self.assertEqual(
            result["hypothesis"],
            "Claim"
        )

        self.assertGreaterEqual(
            result["batch_latency_seconds"],
            0
        )

        self.assertEqual(
            len(result["logits"]),
            3
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)
