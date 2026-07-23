# Results

**Model:** multinomial logistic regression (Spark MLlib), inverse-frequency class weights
**Features:** 2048-dim InceptionV3 embedding + one-hot metadata (age, sex, localization, dx_type)
**Split:** 80/20, random at the row level — see the caveat at the bottom

---

## Ablation: metadata-only vs multimodal

| Model | Accuracy | Weighted F1 | Macro F1 |
|---|---|---|---|
| Metadata only | 0.70 | 0.65 | 0.40 |
| Multimodal | 0.78 | 0.75 | 0.58 |
| **Delta** | **+0.08** | **+0.10** | **+0.18** |

The interesting number is the last one. Accuracy improves by 8 points, but macro F1 — which weights all seven classes equally regardless of size — improves by 18. The image embeddings are contributing most where the metadata baseline is weakest: the rare classes.

That asymmetry is the finding. A metadata-only model can do reasonably well on aggregate metrics by learning that most lesions are nevi, but it has almost nothing to say about a melanoma. Adding visual features changes that.

## Why accuracy is the wrong headline

67% of the dataset is a single benign class (NV). A model that predicts "nevus" unconditionally scores 0.67 accuracy without learning anything at all. Against that baseline:

- 0.78 accuracy is +11 points over a constant prediction
- 0.58 macro F1 is a far larger improvement over the ~0.11 macro F1 a constant predictor would achieve

Any report of this task that leads with accuracy alone is hiding the class imbalance.

## Clinical framing

In a triage setting the two error types are not symmetric:

- **False positive** (benign flagged as suspicious) → an unnecessary dermatologist referral
- **False negative** (malignant classified as benign) → a missed cancer

So recall on MEL, BCC and AKIEC matters more than precision on those classes, and more than overall accuracy. Current predictions use argmax over class probabilities, which implicitly treats both error types as equally costly. Threshold calibration for the malignant classes is the highest-value unimplemented change in this repo.

---

## Caveat on these numbers

These metrics come from a **row-level random split**. HAM10000 contains multiple images of the same physical lesion sharing a `lesion_id`, so sibling images appear on both sides of the train/test boundary and the model is partly recognising lesions it has already seen.

`src/data_prep.py` implements a `lesion_id`-grouped split (`GROUP_SPLIT_BY_LESION = True`), which is the correct protocol. The numbers above have not yet been regenerated under it, and the honest expectation is that they will fall — most published re-evaluations of this kind lose several points of macro F1.

Treat the table above as an optimistic ceiling, not a validated score.
