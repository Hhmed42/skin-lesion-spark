# Multimodal Skin Lesion Classification with Spark MLlib

A distributed 7-class classifier for dermoscopic skin lesion triage, built on Apache Spark. Combines pretrained CNN image embeddings with patient metadata to answer a specific question: **does image data add measurable predictive value over patient metadata alone?**

It does — macro F1 improves from **0.40 to 0.58** — and the gain shows up exactly where it matters, in the rare malignant classes.

---

## Why this project exists

Most skin lesion classifiers on GitHub report a single accuracy figure on a dataset where 67% of samples belong to one benign class. Accuracy of 0.78 sounds respectable until you notice that predicting "nevus" for every image scores 0.67 without a model at all.

This project is built around that problem:

1. **Distributed by design.** The full pipeline — embedding extraction, feature assembly, training, evaluation — runs in Spark, so it scales past a single machine's memory.
2. **Evaluated honestly.** Macro F1 and per-class recall are the headline metrics. Accuracy is reported but treated as the least informative number on the page.
3. **Framed as triage, not diagnosis.** In a screening context a false positive costs a dermatologist appointment; a false negative can cost a life. The model is tuned and discussed with that asymmetry in mind.

---

## Results

**Dataset:** HAM10000 / ISIC (~10,015 dermoscopic images with matched patient metadata)
**Model:** Multinomial logistic regression (Spark MLlib) with inverse-frequency class weights

### Does multimodal beat metadata alone?

| Model | Accuracy | Weighted F1 | Macro F1 |
|---|---|---|---|
| Metadata only (age, sex, localization, dx_type) | 0.70 | 0.65 | 0.40 |
| **Multimodal (metadata + image embeddings)** | **0.78** | **0.75** | **0.58** |

The accuracy gain is +8 points. The **macro F1 gain is +18 points** — image features help disproportionately on the rare classes, which is the entire point of the exercise. A metadata-only model essentially learns the base rate; the multimodal model learns the lesions.

### Class distribution

| Class | Description | Count | Share |
|---|---|---|---|
| NV | Melanocytic nevus (benign) | 6,705 | 66.9% |
| MEL | **Melanoma (malignant)** | 1,113 | 11.1% |
| BKL | Benign keratosis | 1,099 | 11.0% |
| BCC | **Basal cell carcinoma (malignant)** | 514 | 5.1% |
| AKIEC | **Actinic keratosis (pre-malignant)** | 327 | 3.3% |
| VASC | Vascular lesion | 142 | 1.4% |
| DF | Dermatofibroma | 115 | 1.1% |

A 58:1 ratio between the largest and smallest class. This is handled with inverse-frequency class weights rather than resampling, so no synthetic images enter the training set.

---

## Architecture

```
JPEG bytes
    │
    ├─ decode → resize 299×299 → InceptionV3 preprocess
    │              │
    │              └─ InceptionV3 (ImageNet weights, include_top=False)
    │                     │
    │                     └─ global average pool → 2048-dim embedding
    │
metadata (age, sex, localization, dx_type)
    │
    ├─ age: median imputation, kept numeric
    └─ categoricals: StringIndexer → OneHotEncoder
                          │
                          ▼
              VectorAssembler → ~2070-dim feature vector
                          │
                          ▼
         LogisticRegression (multinomial, weightCol=classWeight)
                          │
                          ▼
       Accuracy · Weighted F1 · Macro F1 · Per-class P/R/F1 · Confusion matrix
```

**Why transfer learning instead of training a CNN?** Spark MLlib has no convolutional layers. Encoding each image once into a fixed 2048-dim vector makes the images native Spark features, so the whole pipeline stays distributed and the expensive step runs exactly once. The trade-off is real and stated in [Limitations](#limitations): ImageNet features are not dermatology features, and a fine-tuned CNN would almost certainly beat this.

**Why logistic regression?** A baseline you can defend beats a black box you can't. With 2048 features and 10k rows, a linear model is fast, stable, and gives interpretable per-class coefficients — which makes it the right instrument for testing the multimodal hypothesis. Stronger models are the next step, not the starting point.

---

## Quick start

```bash
git clone https://github.com/Hhmed42/skin-lesion-spark.git
cd skin-lesion-spark
pip install -r requirements.txt
```

Download the dataset from [Kaggle: Skin Cancer MNIST HAM10000](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) and arrange it as:

```
data/
├── HAM10000_metadata.csv
└── images/
    ├── ISIC_0024306.jpg
    └── ...
```

Then run the full pipeline:

```bash
python -m src.run_pipeline --data-dir data --output-dir results
```

Or run the stages individually:

```bash
python -m src.features   --data-dir data --output embeddings.parquet
python -m src.train      --features embeddings.parquet --model-dir models/
python -m src.evaluate   --model-dir models/ --features embeddings.parquet
```

Embedding extraction is the slow step (~20–40 min on CPU for 10k images) and is cached to Parquet, so training iterations after the first are fast.

---

## Repository layout

```
├── src/
│   ├── config.py        Paths, class labels, hyperparameters
│   ├── data_prep.py     Metadata loading, lesion-grouped train/test split
│   ├── features.py      InceptionV3 embedding extraction (Spark UDF)
│   ├── train.py         Weighted multinomial LR pipeline
│   ├── evaluate.py      Class-aware metrics + confusion matrix
│   └── run_pipeline.py  End-to-end orchestration
├── results/
│   └── metrics.md       Reported results and per-class breakdown
├── docs/
│   └── methodology.md   Design decisions and their justifications
└── requirements.txt
```

---

## Limitations

Stated plainly, because a model like this is only useful if its failure modes are known.

**This is decision support, not diagnosis.** The output is a ranked triage signal for a clinician, not a determination. No claim of clinical validity is made or implied.

**Lesion-level leakage.** HAM10000 contains multiple images of the same physical lesion under the same `lesion_id`. A naive random split puts sibling images on both sides of the train/test boundary, and the reported metrics are inflated as a result. `data_prep.py` implements a `lesion_id`-grouped split, which is the correct approach; **the headline numbers above predate that fix and were produced under a random split.** They should be read as an optimistic ceiling. Re-running under the grouped split is the first item in Next steps, and the honest expectation is that macro F1 drops.

**Rare-class ceiling.** DF and VASC have roughly 100 training examples each. Class weighting mitigates the imbalance; it does not manufacture information that isn't in the data.

**Demographic generalization.** HAM10000 is drawn predominantly from lighter-skinned European populations. Performance on darker skin tones is untested here and should be assumed worse — a well-documented failure pattern in dermatological ML, not a hypothetical one.

**No threshold calibration yet.** Predictions use argmax over class probabilities. For a screening tool, malignant-class thresholds should be lowered deliberately to trade precision for recall.

---

## Next steps

1. **Re-run under the `lesion_id`-grouped split** and report the corrected metrics alongside the originals.
2. **Calibrate per-class thresholds** to maximize recall on MEL, BCC and AKIEC at an explicitly chosen precision cost.
3. **Stronger Spark-side models** — OneVsRest with GBT, or an MLP on the embeddings — to see how much of the remaining gap is model capacity versus feature quality.
4. **Targeted error analysis** on the most-confused pairs, particularly BCC, where the clinical cost of an error is highest.
5. **Fine-tune the encoder** on dermoscopic images rather than relying on frozen ImageNet weights.

---

## Data & license

Dataset: Tschandl, P., Rosendahl, C. & Kittler, H. *The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions.* Sci. Data 5, 180161 (2018). CC BY-NC 4.0 — non-commercial use.

Code in this repository: MIT.
