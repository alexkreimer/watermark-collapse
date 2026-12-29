# A 12-bit shortcut in a tiny CNN

A 3,488-parameter CNN trained on handwritten digits learned to match images by their watermark. After 12,000 steps, a linear classifier on the frozen embeddings scored **9.7%** when each image kept its watermark and **87.8%** when each view got a fresh one. Random guessing scores 10%.

![Held-out digit accuracy over training. With a fixed watermark it falls to chance. With a fresh watermark it stays near 88%.](results/accuracy.png)

This CPU experiment explores the failure mode in Enigma’s [The Obsessed Encoder](https://www.enigma.inc/posts/obsessed-encoder). It uses a small NumPy model and a simplified loss. It does not replicate the ImageNet training recipe.

## Try it

From the repo root with [uv](https://docs.astral.sh/uv/), run the main comparison for one seed. The data is included. Training only needs NumPy.

```bash
uv run --locked python train.py
uv run --locked python report.py runs/pair-0.csv
```

For a 200-step smoke test, add `--quick` to the training command. To reproduce all [204 recorded checkpoints](results/checkpoints.csv), run the following in Bash.

```bash
for seed in 0 1 2; do
  uv run --locked python train.py --all --seed "$seed"
done
uv run --locked python report.py runs/all-*.csv
```

The report prints **reference means**, then maximum absolute differences for each supplied run. Floating-point results may vary across CPUs. New measurements go in `runs/`. To regenerate the chart with Lato Regular, Bold and Black installed, run `uv run --with pillow python plot.py`.

## What changed between views?

1. Enlarge an 8×8 digit to 16×16 by repeating pixels. Independently shift each view by −1, 0 or +1 original pixel on each axis. Fill exposed edges with the background. No Gaussian noise is added.
2. **After shifting**, add an 8×8 pattern repeated four times. In the fixed condition, the same code follows each training image. In the fresh condition, draw a new code for every view. Both conditions use the same initialization, batches and shifts for a given seed.
3. Train the encoder to make the paired embeddings similar. A penalty encourages random projections to look Gaussian, discouraging constant outputs. Labels are used only for evaluation.

The fixed pattern stays aligned to the frame while the digit moves. This deliberately favors the shortcut. The upsampling also makes local pixel differences especially informative about the pattern.

## What did the CNN preserve?

The table shows means over three training seeds on the same 397 held-out images. Each probe is a ridge classifier fitted on the frozen embeddings of 1,400 training images. Evaluation uses unshifted images and identical deterministic watermarks for the two models.

| Training watermark | Loss ↓ | Digit accuracy | Same image, swap mark | Same mark, swap image |
|---|---:|---:|---:|---:|
| Fresh per view | 0.659 | 87.8% | 0.9792 | 0.0137 |
| Fixed per image | 0.149 | 9.7% | −0.0083 | 0.9996 |

The last two columns are mean cosine similarities after subtracting the training mean. Swapping the digit barely changes the fixed model’s embedding. This shows a strong preference for the watermark. A linear probe cannot rule out every trace of digit information.

### Controls at 6,000 steps

| Digit motion | No mark | Independent tiles | Fresh per view | Fixed per image |
|---|---:|---:|---:|---:|
| None | 65.0% | 85.1% | 83.8% | 69.4% |
| Random shifts | 88.6% | 88.5% | 87.9% | 19.5% |

With static digits and a fixed mark the two views are identical, so only the distribution penalty drives training. After seeing variation across seeds at 6,000 steps, we extended the shifted fixed and fresh runs to 12,000. Final fixed accuracies were 10.1%, 9.8% and 9.3%.

<details>
<summary>Implementation and data credits</summary>

- Two stride-2 convolutions with 2×2 kernels, 8 then 12 channels, ReLU and a linear projection to 16 dimensions. Adam uses a learning rate of 0.003 and 64 pairs per batch.
- The loss is paired mean squared error plus 10 times a characteristic-function penalty evaluated along 64 random directions at frequencies 1 and 2. Reported losses average the last 100 steps or all steps if fewer.
- The [watermark design](https://github.com/Enigma-Incorporated/The-Obsessed-Encoder/blob/37819425727689313ef341f67524688d5ca52d64/common/watermark.py) uses a 3×4 grid of signed Gaussian bumps and a striped origin. We normalize the 32×32 tile to 0.05 sample standard deviation before averaging it down to 8×8. Digit values span 0.6. Inputs are unclipped. Codes derived from image indices can collide.
- CSV modes are `repeat` (fixed), `fresh` (new per view), `control` (new per tile per view) and `clean`. The `shift` flag is 1 for translations. Accuracy is stored as a fraction.
- [Alpaydin & Kaynak (1998), Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The included [scikit-learn digits file](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/datasets/data/digits.csv.gz) is unchanged. We reshuffle its 1,797 examples with seed 42.

</details>
