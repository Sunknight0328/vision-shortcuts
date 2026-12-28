# Vision Shortcuts

A shape classifier gets **100% accuracy** when every test object has its usual background. Change only the background color and accuracy falls to **0%**. What changes if every training object appears on three backgrounds?

![Paired test images and accuracies on matched and rotated backgrounds](report.png)

## Run on a CPU

Use Python 3.10+ and NumPy. The [experiment](experiment.py) synthesizes the entire dataset in memory. No model download, GPU or external data is required.

```sh
python -m pip install -r requirements.txt
python experiment.py --out results.json
python -m unittest -v
```

For the figure, install Matplotlib and run `python plot.py`. The examples on the left illustrate the transformation using a separate seed.

## What changes between runs?

The model is a linear ridge classifier trained on 192 features from average-pooled RGB pixels. The regularization term scales with sample count. Each seed uses 360 training objects and 240 independent test objects, balanced across disks, squares and triangles.

| Training policy | Images per object | Matched | Rotated | All three correct | Prediction changes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Biased, 95% usual color | 1 | 100.0% | 0.0% | 0.0% | 100.0% |
| Random color | 1 | 85.8% | 79.8% | 75.8% | 15.4% |
| Paired, every color | 3 | 84.3% | 84.3% | 83.6% | 1.5% |

Each test object has three versions with identical geometry and noise. **Matched** uses its class-associated color. **Rotated** cycles each class to the next color. **All three correct** counts objects classified correctly under every background. **Prediction changes** counts objects for which any two predictions differ. A model can be consistently wrong, so stability alone is insufficient.

The table averages five seeds. [Raw results](results.json) include every run and sample standard deviations. Rotated accuracy varied by 10.0 percentage points across seeds for random training and 4.4 for paired training, measured by sample standard deviation.

## Interpretation and limits

The same-budget random baseline recovers most of the lost accuracy. Pairing further reduces sensitivity to background swaps, at the cost of three times as many training images. The comparison cannot isolate the effect of pairing from additional exposures. The renderer has three flat colors and a restricted shape distribution. These results say little about natural images or large vision models.

This AI-assisted portfolio experiment uses synthetic images and a classifier trained from scratch.
