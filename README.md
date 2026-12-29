# Vision Shortcuts

A shape classifier scored **100%** on familiar backgrounds and **0%** after a color swap. Training on every color helped, but the first comparison tripled the training set. Would the improvement survive a fairer comparison?

## What survives a fixed training budget?

At **1,080 training images per method**, showing each object on all three colors raised the share of test objects classified correctly on every familiar background from **80.67% to 83.83%**. All five seeds improved. On new colors with a checkerboard pattern, the average gain disappeared.

![Five paired runs. The mean gain was 3.17 percentage points on familiar colors, 1.67 on new colors and negative 0.33 on textured backgrounds.](ablation.svg)

Average image accuracy on familiar colors barely moved (84.14% to 84.06%). The share of objects whose prediction changed under a background swap fell from **7.92% to 0.83%**. Checking each object across conditions revealed a difference the average obscured.

### How the comparison works

Each method receives the same 360 training objects, three exposures per object and the same 120 images per shape–color combination. Each exposure gets fresh pixel noise, shared across methods. Only the assignment of backgrounds changes.

- **Repeat** uses one color per object for all three exposures.
- **Shuffle** randomly redistributes the same colors within each class. Some objects see a color twice or three times.
- **Paired** gives every object each color exactly once.

| Test backgrounds | Repeat | Shuffle | Paired | Paired − shuffle | Seeds won |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training palette | 77.42% | 80.67% | 83.83% | +3.17 pp | 5/5 |
| New palette | 66.50% | 67.08% | 68.75% | +1.67 pp | 3/5 |
| New palette + checker | 65.83% | 66.92% | 66.58% | −0.33 pp | 3/5 |

Each score counts objects classified correctly on **all three variants** within a row. Gains average unrounded differences for the same seed. On the checkerboard, a 5-point loss on one seed outweighed three small wins. Five seeds give little precision about the effect on unfamiliar backgrounds.

The [controlled experiment](ablation.py) fits the models before rendering the 240 test objects from a separate random stream. Every test condition preserves the same shapes and pixel noise. The new palette cycles the RGB channels of each color. The checker adds alternating ±0.12 intensity in 6 × 6 pixel blocks. These are synthetic stress tests on the original test geometries. No natural images were evaluated.

[Per-seed results](ablation.json) include a second run with identical training noise across exposures. Under this setting, pairing gained 3.25 points on the training palette. The paired model in that run reproduces the original three-color training policy.

## Run on a CPU

Use Python 3.10+ and NumPy. The [experiment](experiment.py) synthesizes the entire dataset in memory. No model download, GPU or external data is required.

```sh
python -m pip install -r requirements.txt
python ablation.py --out ablation.json
python plot_ablation.py
python experiment.py --out results.json
python -m unittest -v
```

The [ablation chart](plot_ablation.py) needs only NumPy and the standard library. To regenerate the original figure below, install Matplotlib and run `python plot.py`. The examples on the left use a separate seed.

## Original experiment

![Paired test images and accuracies on matched and rotated backgrounds](report.png)

The model is a linear ridge classifier trained on 192 features from average-pooled RGB pixels. The regularization term scales with sample count. Each seed uses 360 training objects and 240 independent test objects, balanced across disks, squares and triangles.

| Training policy | Images per object | Matched | Rotated | All three correct | Prediction changes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Biased, 95% usual color | 1 | 100.0% | 0.0% | 0.0% | 100.0% |
| Random color | 1 | 85.8% | 79.8% | 75.8% | 15.4% |
| Paired, every color | 3 | 84.3% | 84.3% | 83.6% | 1.5% |

Each test object has three versions with identical geometry and noise. **Matched** uses its class-associated color. **Rotated** cycles each class to the next color. **All three correct** counts objects classified correctly under every background. **Prediction changes** counts objects for which any two predictions differ. A model can be consistently wrong, so stability alone is insufficient.

The table averages five seeds. [Raw results](results.json) include every run and sample standard deviations. Rotated accuracy varied by 10.0 percentage points across seeds for random training and 4.4 for paired training, measured by sample standard deviation.

## Interpretation and limits

The original same-budget random baseline recovers most of the lost accuracy. The paired arm used three times as many training images, motivating the equal-budget follow-up above. Both studies use a restricted shape distribution and a small linear classifier.

Both the original experiment and the new controlled study are AI-assisted portfolio projects with synthetic images and models trained from scratch.
