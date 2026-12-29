# A 12-bit shortcut in a tiny CNN

A 3,488-parameter CNN trained to match two views of a handwritten digit learned to recognize the watermark. **Digit accuracy fell to chance under both training objectives** when each image kept its watermark. Giving each view a fresh watermark preserved digit recognition.

| Training objective | Fresh per view | Fixed per image | Measurements |
|---|---:|---:|---|
| Simplified loss | 87.8% | 9.7% | [204 checkpoints](results/checkpoints.csv) |
| Full LeJEPA loss with SIGReg | 85.2% | 10.4% | [60 checkpoints](results/lejepa.csv) |

These are linear classifier accuracies on 397 held-out images after 12,000 training steps, averaged over three seeds. Random guessing scores 10%.

Inspired by Enigma’s [The Obsessed Encoder](https://www.enigma.inc/posts/obsessed-encoder), both experiments run on CPU with NumPy. The second uses the [official LeJEPA loss](https://github.com/galilai-group/lejepa/blob/main/MINIMAL.md) in a small, deliberately controlled setting. Both use two views, 64 images per batch and the same CNN. The official training example uses a vision transformer, a separate projection head, four views and larger batches.

[Read the Twitter thread](thread.md) · [Full LeJEPA protocol](LEJEPA.md) · [Simplified loss protocol](#experiment-1-simplified-loss)

## Inspect both experiments

The data and results are included. From the repository root, use [uv](https://docs.astral.sh/uv/) to print the recorded means and check the full loss and gradients.

```bash
uv run --locked python report.py
uv run --locked python lejepa_report.py
uv run --locked python check_lejepa.py
```

## Experiment 2. Full LeJEPA loss

![With the full LeJEPA loss, accuracy falls to 10.4% with a fixed mark and reaches 85.2% with fresh marks.](results/lejepa.png)

When we held the watermark fixed and swapped the digit, mean embedding similarity was **0.9999**. Keeping the image and swapping the mark gave **−0.0175**. Even the SIGReg penalty was lower for the model that learned the shortcut (1.161 vs. 3.627).

The [NumPy implementation](lejepa.py) uses 256 random directions and all 17 integration points. Run the comparison for one seed below or [retrain all six runs](LEJEPA.md#reproduce).

```bash
uv run --locked python lejepa.py --mode repeat --seed 0
uv run --locked python lejepa.py --mode fresh --seed 0
```

## Experiment 1. Simplified loss

![Digit accuracy with the simplified loss falls to 9.7% for the fixed mark and reaches 87.8% for fresh marks.](results/accuracy.png)

The [original implementation](train.py) uses paired mean squared error and a Gaussianity penalty with 64 directions and two frequencies. Run both watermark conditions for one seed.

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

## Shared experimental setup

1. Enlarge an 8×8 digit to 16×16 by repeating pixels. Independently shift each view by −1, 0 or +1 original pixel on each axis. Fill exposed edges with the background. No Gaussian noise is added.
2. **After shifting**, add an 8×8 pattern repeated four times. In the fixed condition, the same code follows each training image. In the fresh condition, draw a new code for every view. Both conditions use the same initialization, batches and shifts for a given seed.
3. Train the encoder to make the paired embeddings similar. A penalty encourages random projections to look Gaussian, discouraging constant outputs. Labels are used only for evaluation.

The fixed pattern stays aligned to the frame while the digit moves. This deliberately favors the shortcut. The upsampling also makes local pixel differences especially informative about the pattern.

## Simplified loss results and controls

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
- The simplified loss is paired mean squared error plus 10 times a characteristic-function penalty evaluated along 64 random directions at frequencies 1 and 2. Reported losses average the last 100 steps or all steps if fewer.
- The [watermark design](https://github.com/Enigma-Incorporated/The-Obsessed-Encoder/blob/37819425727689313ef341f67524688d5ca52d64/common/watermark.py) uses a 3×4 grid of signed Gaussian bumps and a striped origin. We normalize the 32×32 tile to 0.05 sample standard deviation before averaging it down to 8×8. Digit values span 0.6. Inputs are unclipped. Codes derived from image indices can collide.
- CSV modes are `repeat` (fixed), `fresh` (new per view), `control` (new per tile per view) and `clean`. The `shift` flag is 1 for translations. Accuracy is stored as a fraction.
- [Alpaydin & Kaynak (1998), Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The included [scikit-learn digits file](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/datasets/data/digits.csv.gz) is unchanged. We reshuffle its 1,797 examples with seed 42.

</details>
