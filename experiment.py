"""A paired sensitivity test for an RGB shape classifier. No external datasets."""
import argparse
import json
from pathlib import Path

import numpy as np

SHAPES = ("disk", "square", "triangle")
COLORS = np.array([[0.13, 0.47, 0.55], [0.78, 0.34, 0.18], [0.39, 0.30, 0.65]])
METRICS = ("matched", "rotated", "uniform", "all_correct", "flip")
SEEDS = (7, 17, 27, 37, 47)


def scenes(seed, per_class):
    """Draw object geometry and one noise field per object."""
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(3), per_class)
    n = len(labels)
    y, x = np.mgrid[-11.5:12:1, -11.5:12:1]
    # Compute an inscribed equilateral triangle via three half-planes.
    dx, dy = rng.uniform(-2.2, 2.2, (2, n, 1, 1))
    x, y = x - dx, y - dy
    a = rng.uniform(-.25, .25, (n, 1, 1))
    x, y = x*np.cos(a) - y*np.sin(a), x*np.sin(a) + y*np.cos(a)
    r = rng.uniform(4.9, 6.4, (n, 1, 1))
    disk = x*x + y*y <= r*r
    square = np.maximum(abs(x), abs(y)) <= .89*r
    tri = (y <= .7*r) & (y >= np.sqrt(3)*abs(x) - 1.4*r)
    masks = np.choose(labels[:, None, None], (disk, square, tri))
    noise = rng.normal(0, .045, (n, 1, 24, 24, 3))
    return masks, noise, labels


def composite(masks, noise, backgrounds):
    """Backgrounds broadcast over object, presentation, height, width and RGB."""
    pixels = np.where(masks[:, None, :, :, None], .94, backgrounds)
    return (pixels + noise).clip(0, 1)


def render(seed, per_class):
    """Produce N x 3 variants. Position, scale, orientation and noise stay fixed per row."""
    masks, noise, labels = scenes(seed, per_class)
    return composite(masks, noise, COLORS[None, :, None, None, :]), labels


def features(images):
    """Average non-overlapping 3 x 3 cells. No shape masks enter the model."""
    return images.reshape(-1, 8, 3, 8, 3, 3).mean(axis=(2, 4)).reshape(-1, 192)


def fit(x, y, penalty=0.025):
    """Multiclass ridge regression, with a separate unpenalized intercept."""
    center = x.mean(0)
    targets = np.eye(3)[y]
    offset = targets.mean(0)
    z = x - center
    weights = np.linalg.solve(z.T @ z + len(x)*penalty*np.eye(z.shape[1]), z.T @ (targets - offset))
    return weights, offset - center @ weights


def scores(pred, labels):
    """Column j is the prediction for background j, independent of shape identity."""
    rows = np.arange(len(labels))
    matched = pred[rows, labels]
    rotated = pred[rows, (labels + 1) % 3]
    correct = pred == labels[:, None]
    return dict(zip(METRICS, map(float, (
        (matched == labels).mean(), (rotated == labels).mean(), correct.mean(),
        correct.all(axis=1).mean(), (pred != pred[:, :1]).any(axis=1).mean()
    ))))


def run(seed, per_train=120, per_test=80):
    train_seed, test_seed, assign_seed = np.random.SeedSequence(seed).spawn(3)
    train, y = render(train_seed, per_train)
    test, labels = render(test_seed, per_test)
    rows = np.arange(len(y))
    rng = np.random.default_rng(assign_seed)
    # Use exactly 95% matched backgrounds at the default size, in every class.
    biased = y.copy()
    for k in range(3):
        idx = rng.choice(rows[y == k], round(.05*per_train), replace=False)
        biased[idx] = (k + rng.integers(1, 3, len(idx))) % 3
    train_x = features(train).reshape(len(y), 3, -1)
    test_x = features(test)
    shuffled = rng.integers(3, size=len(y))
    plans = {
        "biased": (train_x[rows, biased], y),
        "randomized": (train_x[rows, shuffled], y),
        "paired": (train_x.reshape(3*len(y), -1), np.repeat(y, 3)),
    }
    results = {}
    for name, (x, targets) in plans.items():
        w, b = fit(x, targets)
        predictions = (test_x @ w + b).argmax(1).reshape(len(labels), 3)
        results[name] = scores(predictions, labels)
    return results


def report():
    runs = [run(seed) for seed in SEEDS]
    summary = {}
    for method in runs[0]:
        summary[method] = {}
        for metric in METRICS:
            values = [r[method][metric] for r in runs]
            summary[method][metric] = dict(mean=float(np.mean(values)), sd=float(np.std(values, ddof=1)))
    return dict(seeds=SEEDS, runs=runs, summary=summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Save all runs and summary in JSON.")
    args = parser.parse_args()
    data = report()
    if args.out:
        args.out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"{'training':<14}" + "".join(f"{m:>14}" for m in METRICS))
    for method, row in data["summary"].items():
        print(f"{method:<14}" + "".join(f"{row[m]['mean']:>14.2%}" for m in METRICS))
