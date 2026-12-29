"""Compare balanced colour assignments at fixed training cost on synthetic data."""
import argparse
import json
from pathlib import Path

import numpy as np

from experiment import COLORS, SEEDS, composite, features, fit, scenes

POLICIES = ("repeat", "shuffle", "paired")
TESTS = ("seen", "new", "checker")


def assignments(labels, seed):
    """Keep the class-by-colour table identical, including for random assignments."""
    rng = np.random.default_rng(seed)
    paired = np.tile(np.arange(3), (len(labels), 1))
    repeated, shuffled = np.empty_like(paired), np.empty_like(paired)
    for k in range(3):
        rows = np.flatnonzero(labels == k)
        if len(rows) % 3:
            raise ValueError("Use a multiple of three objects per class.")
        balanced = np.tile(np.arange(3), len(rows) // 3)
        repeated[rows] = rng.permutation(balanced)[:, None]
        shuffled[rows] = rng.permutation(paired[rows].ravel()).reshape(-1, 3)
    return dict(zip(POLICIES, (repeated, shuffled, paired)))


def test_backgrounds():
    """Apply a channel rotation, then add a fixed zero-mean checker pattern."""
    seen = COLORS[None, :, None, None, :]
    new = np.roll(seen, 1, axis=-1)
    x, y = np.indices((24, 24))
    pattern = 2 * ((x // 6 + y // 6) % 2) - 1
    checker = new + 0.12 * pattern[None, None, :, :, None]
    return dict(zip(TESTS, (seen, new, checker)))


def measure(pred, labels):
    correct = pred == labels[:, None]
    return {
        "accuracy": float(correct.mean()),
        "all_correct": float(correct.all(axis=1).mean()),
        "flip": float((pred != pred[:, :1]).any(axis=1).mean()),
    }


def run(seed, per_train=120, per_test=80):
    # The first two streams match the original experiment. No test feedback enters fit.
    train_rng, test_rng, assign_rng, noise_rng = np.random.SeedSequence(seed).spawn(4)
    masks, noise, y = scenes(train_rng, per_train)
    plans = assignments(y, assign_rng)
    fresh = np.random.default_rng(noise_rng).normal(0, 0.045, (len(y), 3, 24, 24, 3))
    models = {}
    for mode, field in (("shared", noise), ("fresh", fresh)):
        models[mode] = {}
        for name, ids in plans.items():
            pixels = composite(masks, field, COLORS[ids, None, None, :])
            models[mode][name] = fit(features(pixels), np.repeat(y, 3))

    test_masks, test_noise, labels = scenes(test_rng, per_test)
    test_x = {k: features(composite(test_masks, test_noise, bg))
              for k, bg in test_backgrounds().items()}
    results = {}
    for mode, methods in models.items():
        results[mode] = {}
        for name, (w, b) in methods.items():
            results[mode][name] = {
                k: measure((x @ w + b).argmax(1).reshape(len(labels), 3), labels)
                for k, x in test_x.items()
            }
    return results


def summarize(runs):
    means, differences = {}, {}
    for mode in ("shared", "fresh"):
        means[mode] = {}
        differences[mode] = {}
        for test in TESTS:
            series = {
                name: {metric: np.array([r[mode][name][test][metric] for r in runs])
                       for metric in ("accuracy", "all_correct", "flip")}
                for name in POLICIES
            }
            means[mode][test] = {
                method: {m: float(v.mean()) for m, v in metrics.items()}
                for method, metrics in series.items()
            }
            delta = 100 * (series["paired"]["all_correct"] - series["shuffle"]["all_correct"])
            differences[mode][test] = {
                "by_seed_pp": delta.tolist(), "mean_pp": float(delta.mean()),
                "sd_pp": float(delta.std(ddof=1)), "wins": int((delta > 0).sum()),
            }
    return means, differences


def report():
    runs = [run(seed) for seed in SEEDS]
    means, deltas = summarize(runs)
    return {"seeds": SEEDS, "training_objects": 360, "training_rows": 1080,
            "test_objects": 240, "means": means, "paired_minus_shuffle_all_correct": deltas,
            "runs": runs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write all scores as JSON.")
    args = parser.parse_args()
    data = report()
    if args.out:
        args.out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print("All three variants correct, averaged across seeds")
    print(f"{'noise':10}{'test':10}" + "".join(f"{name:>11}" for name in POLICIES)
          + "     gain (pp)    wins")
    for mode, tests in data["means"].items():
        for test, methods in tests.items():
            delta = data["paired_minus_shuffle_all_correct"][mode][test]
            print(f"{mode:10}{test:10}" +
                  "".join(f"{methods[name]['all_correct']:>11.2%}" for name in POLICIES)
                  + f" {delta['mean_pp']:>+12.2f} {delta['wins']:>6}/{len(SEEDS)}")
