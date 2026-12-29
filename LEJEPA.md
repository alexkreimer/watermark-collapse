# Does the shortcut survive the full LeJEPA loss?

This follow-up keeps the [tiny CNN and digits protocol](README.md) and implements the objective in [LeJEPA’s official minimal example](https://github.com/galilai-group/lejepa/blob/main/MINIMAL.md). The reference used by Enigma is [pinned here](https://github.com/Enigma-Incorporated/The-Obsessed-Encoder/blob/37819425727689313ef341f67524688d5ca52d64/lejepa/lejepa_minimal.py#L48-L66).

After 12,000 steps, digit accuracy averaged **10.4% with a fixed watermark** versus **85.2% with a fresh one**. Uniform guessing gives 10%. Fixed-watermark accuracies were 8.6%, 11.3% and 11.3%.

| Training pattern | Total loss | Invariance | SIGReg | Same image, swap mark | Same mark, swap image |
|---|---:|---:|---:|---:|---:|
| Fixed | 0.0233 | 0.000097 | 1.161 | −0.0175 | 0.9999 |
| Fresh | 0.1312 | 0.059864 | 3.627 | 0.9834 | 0.0145 |

![Linear probe accuracy under the full LeJEPA objective](results/lejepa.png)

## Reproduce

Run from the project root with uv. Training and validation require only NumPy. The first two commands check the objective and summarize the [recorded measurements](results/lejepa.csv). The loop retrains the two conditions across three seeds without overwriting the reference data.

```bash
uv run --locked python check_lejepa.py
uv run --locked python lejepa_report.py
for seed in 0 1 2; do
  for mode in repeat fresh; do
    uv run --locked python lejepa.py --mode "$mode" --seed "$seed"
  done
done
uv run --locked python lejepa_report.py --runs
```

To redraw the figure from the recorded data, install the Lato font family and run `uv run --with pillow python plot_lejepa.py`.

## What changed?

- Use the mean squared deviation from each image’s mean embedding across views. Weight this invariance term by 0.98.
- Weight SIGReg by 0.02. Sample 256 unit directions anew each step, shared across views. For each view and direction, estimate the characteristic function across the batch. Integrate its squared distance to the standard normal characteristic function with a Gaussian window. Use all 17 evenly spaced points on [0, 3], trapezoidal weights and symmetry, then multiply by batch size and average across views and directions.
- The CPU implementation uses NumPy and explicit derivatives. The independent check uses a complex exponential on the full symmetric grid from −3 to 3 and compares directional derivatives to finite differences for two and four views.

## What stayed the same?

The CNN has 3,488 weights. It outputs 16 numbers per image. Training uses two views of 64 images per step and Adam at 0.003. Independently translate the digits by up to one original pixel on each axis, then apply the watermark. No extra pixel noise is added. Each seed pairs the same batches, shifts, initial weights and SIGReg directions across conditions. The fixed pattern is tied to the image. The fresh pattern is resampled for each view. Evaluation uses identical unshifted images and fixed patterns for both models.

This tests the full loss in a deliberately favorable setup for the watermark. The official example uses four views, batch size 256, a ViT and a separate projection head. Here the probe sees the CNN’s final 16 outputs directly. Chance-level digit accuracy says little about what an earlier layer or a nonlinear decoder might recover.

The CSV records probe accuracy on 397 held-out images and centered cosine similarity after swapping the watermark or the image. Loss, invariance and SIGReg are training averages over the most recent 100 steps, or fewer at the first checkpoint. Seeds share one split. See the [original README](README.md) for dataset credits and the baseline experiment.
