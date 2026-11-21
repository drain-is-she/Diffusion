"""Synthetic image validation tests; no trained classifier is loaded."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from conditional_DDMP.classifier_inference import MNISTClassifier


class ClassifierInputTests(unittest.TestCase):
    def setUp(self):
        self.classifier = MNISTClassifier.__new__(MNISTClassifier)
        self.classifier.device = "cpu"
        self.classifier.model = Mock(side_effect=lambda images: torch.zeros(len(images), 10))

    def test_valid_shapes_and_normalization(self):
        for shape in [(28, 28), (2, 28, 28), (2, 1, 28, 28)]:
            for image_range, low in [("zero_one", 0.0), ("minus_one_one", -1.0)]:
                with self.subTest(shape=shape, image_range=image_range):
                    images = torch.linspace(low, 1, 784).reshape(28, 28).expand(shape)
                    predictions, confidence = self.classifier.predict(images, image_range)
                    actual = self.classifier.model.call_args.args[0]
                    expected = images.reshape(-1, 1, 28, 28)
                    if image_range == "minus_one_one":
                        expected = (expected + 1) / 2
                    torch.testing.assert_close(actual, (expected - 0.1307) / 0.3081)
                    self.assertEqual(predictions.shape, (len(actual),))
                    torch.testing.assert_close(confidence, torch.full((len(actual),), 0.1))

    def test_rejects_nonfinite_pixels_before_model(self):
        for value in [float("nan"), float("inf"), -float("inf")]:
            with self.subTest(value=value):
                images = torch.zeros(28, 28)
                images[0, 0] = value
                with self.assertRaisesRegex(ValueError, "finite"):
                    self.classifier.predict(images)
        self.classifier.model.assert_not_called()

    def test_rejects_pixels_outside_declared_range(self):
        for image_range, value in [("zero_one", -0.01), ("zero_one", 1.01),
                                   ("minus_one_one", -1.01), ("minus_one_one", 1.01)]:
            with self.subTest(image_range=image_range, value=value):
                with self.assertRaisesRegex(ValueError, "pixel values"):
                    self.classifier.predict(torch.full((28, 28), value), image_range)
        self.classifier.model.assert_not_called()

    def test_rejects_empty_batch(self):
        with self.assertRaisesRegex(ValueError, "nonempty"):
            self.classifier.predict(torch.empty(0, 1, 28, 28))
        self.classifier.model.assert_not_called()


if __name__ == "__main__":
    unittest.main()
