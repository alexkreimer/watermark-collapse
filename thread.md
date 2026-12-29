1/4 Can a 12-bit watermark take over a tiny CNN? I tried two training objectives on handwritten digits. With both, the training loss fell while a classifier reading the CNN’s output dropped to chance.

Inspired by Enigma’s “The Obsessed Encoder.”

2/4 I trained a 3,488-parameter CNN on CPU to match two views of each digit. I shifted the digit by up to one pixel, then added the watermark. No extra noise.

The key question was whether the watermark stayed the same across views.

3/4 I froze each CNN and trained a linear classifier to read the digits. After 12,000 steps, averaged over 3 seeds:

Fresh vs. fixed watermark
• Simplified loss → 87.8% vs. 9.7%
• Full LeJEPA loss → 85.2% vs. 10.4%

Chance is 10%.

4/4 With the full LeJEPA loss, I kept the watermark and swapped the digit. The embeddings barely moved (0.9999 cosine similarity). Even the SIGReg penalty was lower for the model that learned the shortcut.

Code, data and both experiments
https://github.com/alexkreimer/watermark-collapse
