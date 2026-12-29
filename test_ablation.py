import json
import unittest
from pathlib import Path
from unittest.mock import patch
from xml.etree.ElementTree import fromstring

import numpy as np

import ablation
from experiment import COLORS, SEEDS, composite, fit, run, scenes
from plot_ablation import chart


class TestControls(unittest.TestCase):
    def test_training_assignment_counts(self):
        labels = np.repeat(np.arange(3), 120)
        plans = ablation.assignments(labels, 42)
        for name, ids in plans.items():
            self.assertEqual(ids.shape, (360, 3))
            np.testing.assert_array_equal(ids, ablation.assignments(labels, 42)[name])
            for k in range(3):
                np.testing.assert_array_equal(np.bincount(ids[labels == k].ravel()),
                                              [120, 120, 120])
        self.assertTrue((plans["repeat"] == plans["repeat"][:, :1]).all())
        self.assertTrue((np.sort(plans["paired"]) == np.arange(3)).all())
        choices = [len(set(row)) for row in plans["shuffle"]]
        self.assertEqual(set(choices), {1, 2, 3})
        with self.assertRaises(ValueError):
            ablation.assignments(np.repeat(np.arange(3), 5), 42)

    def test_test_conditions_keep_every_foreground_pixel(self):
        masks, noise, _ = scenes(18, 6)
        expected = (0.94 + noise[:, 0]).clip(0, 1)[masks]
        for bg in ablation.test_backgrounds().values():
            images = composite(masks, noise, bg)
            for j in range(3):
                np.testing.assert_array_equal(images[:, j][masks], expected)

    def test_palette_is_held_out_and_texture_preserves_mean(self):
        b = ablation.test_backgrounds()
        flat = b["new"].reshape(3, 3)
        for colour in flat:
            self.assertFalse((COLORS == colour).all(axis=1).any())
        np.testing.assert_allclose(b["checker"].mean(axis=(2, 3))[0], flat)
        self.assertTrue(np.allclose(b["checker"].std(axis=(2, 3)), 0.12))

    def test_fitting_is_insensitive_to_test_size(self):
        # Verify the actual rows and targets seen by every fit, including row order.
        with patch("ablation.fit", wraps=fit) as trainer:
            ablation.run(17, 12, 10)
            ablation.run(17, 12, 15)
        self.assertEqual(trainer.call_count, 12)
        for i in range(6):
            x, y = trainer.call_args_list[i].args
            other_x, other_y = trainer.call_args_list[6 + i].args
            self.assertEqual(x.shape, (108, 192))
            np.testing.assert_array_equal(x, other_x)
            np.testing.assert_array_equal(y, other_y)
        self.assertEqual(len(np.unique(trainer.call_args_list[0].args[0], axis=0)), 36)
        self.assertEqual(len(np.unique(trainer.call_args_list[3].args[0], axis=0)), 108)

    def test_shared_paired_reproduces_original_method(self):
        old = run(7, 12, 9)["paired"]
        new = ablation.run(7, 12, 9)["shared"]["paired"]["seen"]
        self.assertEqual(new, dict(accuracy=old["uniform"], all_correct=old["all_correct"],
                                   flip=old["flip"]))

    def test_consistently_wrong_is_not_robust(self):
        score = ablation.measure(np.zeros((3, 3), dtype=int), np.arange(3))
        self.assertEqual(score["all_correct"], 1/3)
        self.assertEqual(score["flip"], 0)

    def test_saved_results_and_plot(self):
        root = Path(__file__).parent
        data = json.loads((root / "ablation.json").read_text(encoding="utf-8"))
        self.assertEqual(tuple(data["seeds"]), SEEDS)
        self.assertEqual(len(data["runs"]), len(SEEDS))
        means, deltas = ablation.summarize(data["runs"])
        self.assertEqual(means, data["means"])
        self.assertEqual(deltas, data["paired_minus_shuffle_all_correct"])
        svg = chart(data)
        self.assertEqual((root / "ablation.svg").read_text(encoding="utf-8"), svg)
        self.assertEqual(len(fromstring(svg).findall(".//{*}circle")), 3 * len(SEEDS))


if __name__ == "__main__":
    unittest.main()
