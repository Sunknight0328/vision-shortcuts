import unittest

import numpy as np

from experiment import render, features, scores, fit, run


class TestExperiment(unittest.TestCase):
    def test_pairs_only_change_the_background(self):
        images, labels = render(91, 5)
        self.assertEqual(images.shape, (15, 3, 24, 24, 3))
        np.testing.assert_array_equal(np.bincount(labels), [5, 5, 5])
        np.testing.assert_array_equal(images[:, 0, 12, 12], images[:, 1, 12, 12])
        self.assertTrue((images[:, 0, 0, 0] != images[:, 1, 0, 0]).any(axis=1).all())
        np.testing.assert_array_equal(images, render(91, 5)[0])

    def test_feature_rows_preserve_image_order(self):
        x, _ = render(12, 3)
        np.testing.assert_allclose(features(x)[4], features(x[1, 1])[0])
        self.assertEqual(features(x).shape, (27, 192))

    def test_color_only_predictor(self):
        p = np.tile(np.arange(3), (3, 1))
        s = scores(p, np.arange(3))
        self.assertEqual(s["matched"], 1)
        self.assertEqual(s["rotated"], 0)
        self.assertEqual(s["uniform"], 1/3)
        self.assertEqual(s["all_correct"], 0)
        self.assertEqual(s["flip"], 1)

    def test_constant_wrong_label_is_stable(self):
        s = scores(np.zeros((3, 3), dtype=int), np.arange(3))
        self.assertEqual(s["all_correct"], 1/3)
        self.assertEqual(s["flip"], 0)

    def test_ridge_is_invariant_to_replicating_all_samples(self):
        x = np.eye(3)
        w, b = fit(x, np.arange(3))
        w2, b2 = fit(np.tile(x, (3, 1)), np.tile(np.arange(3), 3))
        np.testing.assert_allclose(w, w2)
        np.testing.assert_allclose(b, b2)

    def test_metrics_consistent(self):
        for s in run(123, 30, 15).values():
            self.assertLessEqual(s["all_correct"], s["uniform"])
            self.assertLessEqual(s["all_correct"] + s["flip"], 1 + 1e-12)


if __name__ == "__main__":
    unittest.main()
