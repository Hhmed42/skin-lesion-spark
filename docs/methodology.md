# Methodology: decisions and their justifications

Every choice in this pipeline had at least one plausible alternative. This document records what was chosen and why, so the reasoning is auditable rather than implicit.

---

## Why Spark for a 10,000-row dataset?

Ten thousand rows fits comfortably in memory on a laptop, so Spark is genuine overkill for HAM10000 as-is. It was chosen because the design question was *how would this work at ISIC scale* — the full ISIC archive is several hundred thousand images and growing. The pipeline is written so the only thing that changes at 500k images is the cluster size.

The honest trade-off: Spark adds meaningful overhead at this data size. A pandas + scikit-learn version of this project would train faster. What it wouldn't do is scale.

## Why frozen InceptionV3 instead of fine-tuning?

Spark MLlib has no convolutional layers, so images must be reduced to fixed-length vectors before they can enter an MLlib pipeline. Options considered:

1. **Frozen pretrained encoder** (chosen) — one forward pass per image, cached to Parquet, distributed cleanly. Fast to iterate against.
2. **Fine-tuned CNN in TensorFlow, Spark for everything else** — better features, but breaks the "one distributed pipeline" property and needs GPU access.
3. **Hand-engineered features** (colour histograms, asymmetry, border irregularity from the ABCD dermoscopy criteria) — interpretable and clinically grounded, but almost certainly weaker than learned features.

The cost of option 1 is stated plainly: ImageNet features were learned to separate cats from cars, not melanoma from nevi. The embeddings are generic. A dermoscopy-fine-tuned encoder would very likely beat this, and that's listed as future work rather than quietly omitted.

## Why logistic regression?

With 2048 features and ~8,000 training rows, the feature-to-sample ratio is already uncomfortable. A linear model with L2 regularisation is the appropriate complexity for that shape of data — a gradient-boosted ensemble would have more room to overfit and less to say for itself.

The larger reason: the experimental question was *do image embeddings add value over metadata*, not *what is the best achievable score*. Testing that question needs a model simple enough that any observed difference is attributable to the features rather than to model capacity. Holding the classifier fixed across both arms of the ablation is what makes the comparison mean something.

## Why class weights instead of resampling?

Three options for a 58:1 imbalance:

- **Oversample the minority classes** — duplicates rare images, and with only ~100 DF examples the model memorises them.
- **Undersample NV** — throws away roughly 5,000 real images.
- **Inverse-frequency class weights** (chosen) — every class contributes equal total weight to the loss, no data is duplicated or discarded.

Weighting also composes cleanly with Spark MLlib, which accepts a `weightCol` directly. SMOTE and similar synthetic approaches were rejected because interpolating between image embeddings produces vectors that correspond to no real lesion.

## Why macro F1 as the headline?

Weighted F1 and accuracy both scale with class size, so both are dominated by NV. Macro F1 averages the per-class F1 scores with equal weight, which means a model that ignores dermatofibroma is penalised as heavily as one that ignores nevi.

Since the clinically important classes are precisely the rare ones, macro F1 is the metric aligned with the task. It's reported first everywhere in this repo for that reason.

## The lesion_id leakage problem

This is the most consequential methodological issue in the project.

HAM10000 includes multiple dermoscopic images of the same physical lesion — different angles, magnifications, or follow-up visits — sharing one `lesion_id`. Splitting rows at random means image A of lesion 42 can land in training while image B of lesion 42 lands in test. The model then "predicts" a lesion it has effectively memorised, and every test metric is inflated.

The fix is a grouped split: partition by `lesion_id` first, then assign whole lesions to train or test. This is implemented in `data_prep.train_test_split` and enabled by default.

The reported metrics predate the fix and were produced under a random split. Rather than delete them, they're published with the caveat attached — the gap between the two protocols is itself informative, and hiding the original numbers would be worse than explaining them.

## What would improve this most, in order

1. Re-run under the grouped split and publish both sets of numbers side by side.
2. Calibrate malignant-class thresholds for recall at an explicitly chosen precision cost.
3. Fine-tune the encoder on dermoscopic images.
4. Evaluate on an external dataset (ISIC 2019/2020) to test whether anything generalises beyond HAM10000's acquisition conditions.
5. Stratify performance by skin tone where labels permit, to quantify rather than assume the demographic gap.
