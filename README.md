# Automatic Product Tagging with Multi-Task Transfer Learning

**MIT 6.S191 Lecture 3 — Deep Computer Vision**

One CNN that looks at a product photo and predicts three things at once: what kind of item it is,
what colour it is, and which season it belongs to.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/fashion-multitask-tagging/blob/main/fashion_multitask_tagging.ipynb)

---

## The problem

An e-commerce catalogue with 44,000 products needs every item tagged by hand. This project
automates that: one photo in, three tags out.

## The question the project answers

The three labels were chosen deliberately, because they need different amounts of visual
understanding:

| Label | Where the information lives | Expected difficulty |
|---|---|---|
| Colour | Raw pixel values | Easy |
| Article type | Shape and structure | Moderate |
| Season | Nowhere in the image | Should be impossible |

A plain black t-shirt photographed on a white background does not *look* like summer or winter.
"Season" is a merchandising decision recorded in a spreadsheet, not a property of the object.

So the project's real finding is not an accuracy number — it is a diagnosis. **If the season head
only matches a majority-class baseline, no amount of extra depth or training will fix it, because
the label was never learnable from this input.** Every head is therefore compared against the
accuracy you would get by always guessing the most common answer.

## Method

### Transfer learning

MobileNetV2 pretrained on ImageNet, with `trainable = False`. The backbone is never updated — only
the layers added on top are trained, which is what makes this runnable on a free Colab GPU.

### Cached feature extraction

Because the backbone is frozen it produces identical output for a given image on every epoch, so
each image is passed through it **once** and the resulting 1280-dimensional vector is kept. Training
then runs on an in-memory array rather than on decoded JPEGs, which removes disk I/O and JPEG
decoding from the epoch loop entirely.

The trade-off: augmentation is impossible under this scheme, since augmented images differ each
epoch and their features could not be reused.

The dataset is deliberately **not shuffled** before extraction — the feature rows must stay aligned
with the label rows, and shuffling would misalign them silently with no error raised.

### Multi-task architecture

```
Input(96, 96, 3)
  → MobileNetV2 (frozen)  ─┐
  → GlobalAveragePooling2D │  run once, cached as (n, 1280)
                           ─┘
Input(1280)
  → Dense(256, relu) → Dropout(0.3)        <- shared understanding
      ├─→ Dense(n_article, softmax)        <- head 1
      ├─→ Dense(n_colour, softmax)         <- head 2
      └─→ Dense(n_season, softmax)         <- head 3
```

Understanding the picture is the expensive computation, and it is identical work regardless of
which question is being asked. Doing it once and sharing it across three heads is cheaper than
training three separate networks.

### Data handling

- Article types and colours are restricted to the most common 20 and 10 respectively. The long tail
  contains classes with a handful of examples that cannot be learned and only add noise.
- `styles.csv` contains malformed rows (extra commas inside product names), read with
  `on_bad_lines='skip'`.
- Rows whose image file is missing are dropped.

## Results

> Fill in after your run, then delete this line.

| Question | Model accuracy | Majority baseline | Gain |
|---|---|---|---|
| Article type | — | — | — |
| Colour | — | — | — |
| Season | — | — | — |

### Findings

> Two or three sentences. Say which article types were confused, and state plainly whether the
> season head beat its baseline and what that implies.

### Behaviour on out-of-catalogue photos

Step 15 tags a batch of user-supplied photos and reports a confidence figure for every prediction,
flagging any item-type call below 50% confidence as `unsure`.

This matters because there are two distinct failure modes, and they have different consequences. A
wrong answer at low confidence means the model recognises it is out of its depth, and a production
system could route those cases to a human reviewer. A wrong answer at high confidence is the
dangerous case: the model has no signal that it is failing, and nothing downstream would catch it.

> Record what happened with your own uploads. How many were right, how many were wrong but flagged
> `unsure`, and how many were confidently wrong?

## Dataset

**Fashion Product Images (Small)** — `paramaggarwal/fashion-product-images-small` on Kaggle.
Around 44,000 product images with a `styles.csv` of labels. Downloaded in Step 2 via `kagglehub`;
not included in this repository.

A full-resolution version exists (`paramaggarwal/fashion-product-images-dataset`) but is far larger.
The small version is sufficient at 96×96 input.

## Running it

1. Open in Colab via the badge above. Runtime → Change runtime type → GPU (a T4 is sufficient; a
   TPU is not worth the configuration effort for a model this size).
2. Run all cells. Step 2 may ask you to sign in to Kaggle the first time.
3. Step 8 is the slow one — it is the single pass of every image through the backbone. Training
   afterwards takes seconds per epoch.
4. Fill in the results table from the output of Step 11.
5. Step 15 opens a file picker. Select several photos at once (Ctrl or Cmd to multi-select); they
   are tagged in one batch and shown as a grid with a summary table underneath. Upload a deliberate
   mix — clean catalogue-style shots alongside cluttered phone photos — so the comparison is
   informative.

## Limitations

- Every training image is a catalogue shot: product centred, plain white background, even studio
  lighting. Step 15 lets you upload arbitrary photos and observe the drop — a demonstration of
  domain shift, and the most likely reason a model like this would disappoint in production.
- The backbone is frozen throughout and its outputs are cached, which rules out both fine-tuning and
  data augmentation. Fine-tuning the upper layers would probably improve article type accuracy, at
  the cost of much longer training.
- Single seed, single train/test split. No error bars.
- Dropping the long tail means the model cannot recognise rare article types at all.
- The three heads are weighted equally in the loss. A deployed system would likely weight them by
  business value.
- The saved model is the head only, which expects 1280-dimensional features rather than an image.
  Any deployment would need the backbone and head combined into a single model first.

## Author

Abdus Samad — PGD Data Science with AI, Deep Learning 2026
