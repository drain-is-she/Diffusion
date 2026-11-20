"""Checkpoint-free CPU regression checks for classifier agreement scoring."""
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from conditional_DDMP.classifier_inference import MNISTClassifier


class ClassifierAccuracyTests(unittest.TestCase):
    def setUp(self):
        # accuracy does not use the model; avoid loading a checkpoint or using CUDA.
        self.classifier = MNISTClassifier.__new__(MNISTClassifier)

    def test_agreement_percentage_for_matching_vectors(self):
        for predictions, labels, expected in [
            ([1, 2], [1, 2], 100.0),
            ([1, 2], [2, 1], 0.0),
            ([1, 2, 3, 4], [1, 2, 0, 0], 50.0),
            ([7], [7], 100.0),
        ]:
            with self.subTest(predictions=predictions, labels=labels):
                self.assertEqual(self.classifier.accuracy(predictions, labels), expected)

    def test_rejects_shapes_that_would_broadcast(self):
        for predictions, labels in [
            ([1, 2], [[1], [2]]),
            ([[1], [2]], [1, 2]),
            ([1, 2], [1]),
            ([1], [1, 2]),
            (1, [1]),
            ([[1, 2]], [[1, 2]]),
        ]:
            with self.subTest(predictions=predictions, labels=labels):
                with self.assertRaisesRegex(ValueError, "nonempty.*1-D.*same shape"):
                    self.classifier.accuracy(predictions, labels)

    def test_rejects_empty_vectors(self):
        with self.assertRaisesRegex(ValueError, "nonempty"):
            self.classifier.accuracy(torch.empty(0, dtype=torch.long), [])


if __name__ == "__main__":
    unittest.main()
