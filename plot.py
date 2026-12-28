"""Draw examples and observed accuracy from the saved experiment."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from experiment import render

root = Path(__file__).resolve().parent
results = json.loads((root / "results.json").read_text(encoding="utf-8"))
ink, muted, teal, plum = "#152E39", "#526972", "#007B73", "#6945AA"
fig = plt.figure(figsize=(11.8, 5.1), facecolor="#F8FAF8")
fig.text(.04, .90, "Does the classifier see the shape?", size=21, weight="bold", color=ink)
fig.text(.04, .83, "Hold the object and noise fixed. Change only the background.", size=12, color=muted)
images, labels = render(42, 1)
for col, title in enumerate(["Matched", "Rotated"]):
    fig.text(.135 + col*.13, .717, title, ha="center", weight="bold", color=ink, size=11)
    for row, shape in enumerate(labels):
        ax = fig.add_axes([.085 + col*.13, .495 - row*.205, .10, .18])
        ax.imshow(images[row, (shape+col) % 3], interpolation="nearest")
        ax.axis("off")
fig.text(.405, .717, "Test accuracy", size=12, weight="bold", color=ink)
for i, (label, color) in enumerate([("Matched", teal), ("Rotated", plum)]):
    fig.text(.72 + .12*i, .717, "●  " + label, size=10.5, color=color, weight="bold")
bars = fig.add_axes([.54, .17, .35, .507], facecolor="none")
for y, (name, desc) in enumerate([("biased", "Biased"), ("randomized", "Randomized"), ("paired", "Paired")]):
    bars.text(-5, 2-y, desc, ha="right", va="center", size=11, weight="bold", color=ink)
    for key, delta, color in [("matched", .15, teal), ("rotated", -.15, plum)]:
        v = results["summary"][name][key]["mean"] * 100
        bars.barh(2-y+delta, v, height=.23, color=color)
        bars.text(v+2, 2-y+delta, f"{v:.1f}%", va="center", color=color, weight="bold", size=10)
bars.set(xlim=(0, 100), ylim=(-.5, 2.5), yticks=[], xticks=[0,25,50,75,100])
bars.spines[:].set_visible(False)
bars.tick_params(axis="x", colors=muted, length=0, pad=5, labelsize=9)
bars.set_axisbelow(True)
bars.grid(axis="x", color="#DAE3E4")
fig.text(.405, .046, f"Mean over {len(results['seeds'])} seeds   /   240 test objects per seed   /   synthetic RGB", size=10, color=muted)
fig.savefig(root / "report.png", dpi=135, metadata={"Software": "Matplotlib"})
