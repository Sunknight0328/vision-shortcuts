"""Render the fixed-budget study as a standalone SVG using only local results."""
import json
from pathlib import Path

import numpy as np

from ablation import TESTS, test_backgrounds

LABELS = ("Training palette", "New palette", "New + checker")
INK, SUBTLE, TEAL, RUST = "#172e35", "#4d6267", "#006f62", "#b3421b"


def chart(data):
    # Percentage points, relative to shuffled assignments. All seeds have equal weight.
    def x(delta):
        return 761 + 23 * delta

    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="526" '
           'viewBox="0 0 1080 526" role="img" aria-labelledby="title desc">',
           '<title id="title">Does colour coverage improve robustness at a fixed budget?</title>',
           '<desc id="desc">All three backgrounds must be classified correctly. '
           'A dot is one seed. Diamonds show average paired differences.</desc>',
           '<rect width="1080" height="526" rx="15" fill="#f9f8f3"/>',
           '<g font-family="Arial, Helvetica, sans-serif">']

    def text(x0, y, label, size=17, color=INK, weight=400, anchor="start"):
        out.append(f'<text x="{x0}" y="{y}" fill="{color}" font-size="{size}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{label}</text>')

    def line(x1, y1, x2, y2, color="#ced8d6", width=1):
        out.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
                   f'stroke="{color}" stroke-width="{width}"/>')

    def swatch(left, top, pixels):
        # A 4 x 4 grid samples the actual clean palette at checker cell centres.
        sample = np.broadcast_to(pixels, (24, 24, 3))[3::6, 3::6]
        for j, row in enumerate(sample):
            for i, rgb in enumerate(row):
                colour = "#%02x%02x%02x" % tuple(np.rint(255 * rgb).astype(int))
                out.append(f'<rect x="{left+8*i}" y="{top+8*j}" width="8" height="8" '
                           f'fill="{colour}"/>')

    text(35, 47, "Does colour coverage help at a fixed budget?", 31, weight=700)
    text(35, 82, "360 training objects   /   1,080 images per method   /   Fresh noise per exposure",
         19, SUBTLE)
    line(35, 105, 1045, 105)
    for left, name, anchor in [(35, "TEST BACKGROUNDS", "start"), (420, "SHUFFLED", "middle"),
                               (535, "PAIRED", "middle"), (787, "PAIRED GAIN (pp)", "middle"),
                               (1000, "MEAN", "middle")]:
        text(left, 141, name, 15, SUBTLE, 700, anchor)
    for tick in range(-6, 9, 2):
        line(x(tick), 161, x(tick), 390, "#748785" if tick == 0 else "#e0e5e1",
             2 if tick == 0 else 1)
        text(x(tick), 413, f"{tick:+d}" if tick else "0", 15, SUBTLE, anchor="middle")

    backgrounds = test_backgrounds()
    for row, test in enumerate(TESTS):
        y = 196 + row * 80
        for i, bg in enumerate(backgrounds[test][0]):
            swatch(35 + i * 36, y - 16, bg)
        text(155, y + 7, LABELS[row], 19, weight=700)
        for left, name in [(420, "shuffle"), (535, "paired")]:
            value = data["means"]["fresh"][test][name]["all_correct"]
            text(left, y + 7, f"{value:.2%}", 20, anchor="middle")
        diff = data["paired_minus_shuffle_all_correct"]["fresh"][test]
        values = diff["by_seed_pp"]
        for i, d in enumerate(values):
            cy = y - 28 + i * 9
            out.append(f'<circle cx="{x(d):.2f}" cy="{cy}" r="4.2" fill="#627c8d"/>')
        avg = diff["mean_pp"]
        color = TEAL if avg > 0 else RUST
        out.append(f'<path d="M{x(avg):.2f} {y+15} l9 9 -9 9 -9 -9 Z" '
                   f'fill="{color}" stroke="#f9f8f3" stroke-width="1.5"/>')
        text(1000, y + 7, f"{avg:+.2f}", 20, color, 700, "middle")

    line(35, 435, 1045, 435)
    text(35, 467, "An object counts only if all three predictions are correct.", 19, weight=700)
    text(35, 498, "Each dot is one of five seeds. Diamonds show mean gains in percentage points "
                   "from unrounded rates.", 17, SUBTLE)
    return "\n".join(out + ["</g>", "</svg>", ""])


if __name__ == "__main__":
    here = Path(__file__).parent
    data = json.loads((here / "ablation.json").read_text(encoding="utf-8"))
    (here / "ablation.svg").write_text(chart(data), encoding="utf-8")
