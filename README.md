# DroneSafe AI — finding safe landing spots from drone camera images

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/osamamuhammed/DroneAi/blob/claude/zealous-archimedes-ick7g7/DroneSafe_AI.ipynb)

A drone that must land on its own needs to know whether the ground below is safe. This project cuts drone photos into small tiles and classifies each tile as **safe to land** or **unsafe**. It compares two methodologies on the same data:

* **Model A — deep learning:** a CNN with transfer learning (**MobileNetV2** pre-trained on ImageNet, fine-tuned).
* **Model B — classical machine learning:** a **Random Forest** on 60 hand-crafted colour, texture and edge features.

Everything (download, preprocessing, training, evaluation, figures) is in one notebook: [`DroneSafe_AI.ipynb`](DroneSafe_AI.ipynb).

---

## Results at a glance

Test set: **5,760 tiles from 60 photos** never used for training or tuning (58.2% unsafe). Each model's threshold was chosen on the validation set to reach ≥ 95 % unsafe recall; the test set was evaluated once.

| Metric (test set, chosen threshold) | Proposal target | Model A — MobileNetV2 CNN | Model B — Random Forest | A − B, 95% CI | Real difference? |
|---|:---:|:---:|:---:|:---:|:---:|
| **Unsafe recall** (main metric) — unsafe tiles caught | ≥ 0.95 | 0.956 ✅ | 0.967 ✅ | -0.011 [-0.020, -0.003] | yes |
| Overall accuracy | 0.85 – 0.90 | 0.921 ✅ | 0.885 ✅ | +0.036 [+0.020, +0.053] | yes |
| Unsafe precision | — | 0.913 | 0.855 | — | — |
| Unsafe F1-score | — | 0.934 | 0.908 | +0.026 [+0.015, +0.040] | yes |
| Safe recall — safe tiles still offered for landing | — | 0.873 | 0.772 | +0.101 [+0.066, +0.143] | yes |
| Precision of "safe" — when it says safe, it is right | — | 0.934 | 0.944 | — | — |
| ROC AUC (threshold-free ranking quality) | — | 0.980 | 0.960 | +0.020 [+0.014, +0.027] | yes |
| Unsafe tiles called safe (dangerous errors) | — | 149 | 111 | — | — |
| Safe tiles called unsafe (lost landing spots) | — | 306 | 549 | — | — |

*"Real difference?" comes from 1,000 bootstrap resamples of the test photos: "yes" means the 95 % interval of A − B excludes zero.*

![Model comparison](outputs/model_comparison.png)

| Practical property | Model A — MobileNetV2 CNN | Model B — Random Forest |
|---|:---:|:---:|
| Decision threshold on P(unsafe) (picked on validation) | 0.31 | 0.40 |
| Landing spot picked in a test photo is truly safe | 57 / 60 | 56 / 60 |
| … picked an unsafe spot | 3 | 3 |
| … refused to land (no safe tile found) | 0 | 1 |
| Training time (CPU) | 28.6 min | 9 s (+ feature extraction) |
| Model file size | 2.5 MB (TFLite, int8 weights) | 15.3 MB (joblib) |
| Time to check one full picture (96 tiles, CPU) | 180 ms | 571 ms |
| Needs a GPU to train in reasonable time | helpful | no |
| Explains its decisions | no (black box; needs Grad-CAM etc.) | partly (feature importance) |
| Features | learned automatically from pixels | designed by hand (60 colour/texture/edge numbers) |

---

## Conclusion: how the two models differ

**Both models meet the proposal's targets** (≥ 95 % unsafe recall, ≥ 85 % accuracy). **Model A (MobileNetV2) is the better model overall.** Model B (Random Forest) is a credible, much cheaper baseline.

**1. Model A separates safe from unsafe ground better.** Its ROC AUC is 0.980 against 0.960, and its ROC curve lies above Model B's almost everywhere. For the same level of caution it makes fewer mistakes, and the bootstrap confirms the gap is real, not luck from a small test set.

**2. Both are equally cautious; A keeps far more landing area.** Each model's threshold was tuned to catch ≥ 95 % of unsafe tiles. On the test set A caught 95.6 % and B caught 96.7 %. To get there, B rejected **22.8 %** of truly safe ground and A rejected only **12.7 %**. A keeps **87.3 %** of safe tiles available for landing, B keeps **77.2 %**: about 10 points more, statistically significant.

B's slightly higher unsafe recall (+1.1 points) is not a sign that B is safer. Its threshold simply landed a little further toward "reject" on this test set, and it paid for that with 243 more lost landing tiles. At equal unsafe recall, A's curve is higher.

**3. Accuracy and F1 also favour A:** accuracy 0.921 vs 0.885 and unsafe F1 0.934 vs 0.908 (both significant).

**4. In the landing scenario the difference shrinks.** Picking the single most confident safe tile in each of the 60 test photos, A chose a truly safe spot 57 times and B 56 times (B refused to land once). Each chose a spot the ground truth calls unsafe 3 times. Choosing one spot is easier than labelling every tile, so both do well. However, **3 bad landings out of 60 (5 %) is too many for a real drone.** That is a limitation of tile-by-tile classification, not of either model; the fix would be to require a buffer of safe neighbouring tiles.

**5. The mistakes are similar in kind.** Most unsafe tiles that either model called safe contain small objects: the dataset's generic "obstacle" class, people, fences, poles. At 128 × 128 px a person seen from 30 m covers only a few pixels. Neither colour statistics nor a lightweight CNN reliably catch them at this resolution. Of the dangerous misses, 62 were missed by both models, 87 by A only and 49 by B only.

**6. Cost and practicality: the trade-off is not where you might expect.**

| | Model A — MobileNetV2 | Model B — Random Forest |
|---|---|---|
| Training | 28.6 min on CPU (a few minutes on a GPU) | 9 s, plus 3.5 min of feature extraction |
| Size on the drone | **2.5 MB** (TFLite) | 15.3 MB |
| Time per picture (CPU) | **180 ms** | 571 ms |
| Explainability | black box | shows which features matter: dark-pixel share (shadows, dark objects), GLCM texture correlation, strong edges |
| Data it needs | benefits from more images | saturates sooner; better features need human design work |

Model B is far cheaper to **train**, but it is *not* cheaper to **run**. Computing 60 hand-crafted features per tile in Python makes it about 3× slower than the quantised CNN, and its 300 trees take up 6× more storage. For onboard use, Model A wins on both counts.

**7. Recommendation.** Use **Model A** as the DroneSafe model: higher quality, smaller and faster on the drone. Keep **Model B** as the baseline that shows what the deep model adds, and as a quick sanity check because its decisions can be explained.

Worthwhile next steps, in order:
1. Require a safe *neighbourhood*, not a single safe tile, before landing.
2. Use smaller tiles or a segmentation model, to catch people and small obstacles.
3. Train Model A for longer. Its validation AUC was still rising at the last epoch (0.9800 at epoch 10 of fine-tuning), so it has not fully converged.

---

## Figures

### The data: Semantic Drone Dataset
400 photos (6000 × 4000 px) of houses and gardens taken 5–30 m above ground, with every pixel labelled as one of 24 classes.

![Dataset examples](outputs/dataset_examples.png)

### Tiles and the safe / unsafe rule
Each photo is cut into 96 tiles (38,400 tiles in total). A tile is **safe** if ≥ 90 % of it is grass, paved area, dirt or gravel, it contains no person, dog, car, bicycle or obstacle pixel, and it has ≤ 1 % of other hazards (water, roof, tree, wall, fence…).

![Tile examples](outputs/tile_examples.png)

### Training Model A (MobileNetV2)
Phase 1 trains only the new classifier head; phase 2 fine-tunes the top of the backbone.

![Training curves](outputs/training_curves.png)

### What Model B (Random Forest) relies on

![Random Forest feature importance](outputs/rf_feature_importance.png)

### Choosing the cautious threshold (validation set)
Lowering the threshold catches more unsafe tiles but gives up safe landing area. Each model gets the highest threshold that still catches ≥ 95 % of unsafe tiles.

![Threshold trade-off](outputs/threshold_tradeoff.png)

### Test set: confusion matrices and ROC curves

![Confusion matrices and ROC](outputs/test_confusion_roc.png)

### Case study: where can the drone land?
Green = safe, red = unsafe, ★ = the tile the model would land on. The right column is the ground truth.

![Case study safety maps](outputs/case_study_safety_maps.png)

### The dangerous mistakes: unsafe tiles called safe

![Missed unsafe tiles](outputs/missed_unsafe_tiles.png)

---

## Method

| Step | What was done |
|---|---|
| Dataset | [Semantic Drone Dataset](http://dronedataset.icg.tugraz.at), Graz University of Technology: 400 images with 24-class pixel labels (Kaggle mirror `bulentsiyah/semantic-drone-dataset`) |
| Tiles | photo decoded at 1/4 scale → 12 × 8 grid of 125 px tiles (500 px of the original each) → resized to 128 × 128 |
| Labels | the safe / unsafe rule above, computed from the pixel labels. **Unsafe = positive class** |
| Split | by photo, in **blocks of 10 consecutive frames** so near-duplicate neighbouring frames never cross splits: 280 / 60 / 60 photos = 26,880 / 5,760 / 5,760 tiles (70 / 15 / 15 %) |
| Model A | MobileNetV2 (ImageNet) + GAP + dropout + sigmoid; augmentation (flip, rotate, brightness, contrast); class weights; head training (lr 1e-3) then fine-tuning of the top ~54 layers (lr 2e-5); early stopping on validation AUC |
| Model B | 60 features: HSV histograms, RGB mean/std, LBP texture histogram, gradient/edge statistics, GLCM texture → Random Forest, 300 trees, balanced class weights |
| Threshold | highest threshold with validation unsafe recall ≥ 0.95, chosen separately for each model |
| Evaluation | test set once: unsafe recall, accuracy, precision, F1, safe recall, safe precision, confusion matrix, ROC AUC, photo-level bootstrap CIs |
| Deployment | Model A exported to TensorFlow Lite (int8 weights); Model B saved with joblib |

## How to run it

1. Click **Open in Colab** above.
2. *Runtime → Change runtime type → T4 GPU*.
3. *Runtime → Run all*. The dataset (about 3.9 GB) downloads automatically; no Kaggle account is needed.

It takes about 20–25 minutes on a Colab T4 GPU, or 45–60 minutes on CPU. Results from a different run (especially GPU vs. CPU) will differ slightly, by about ±1 point. The numbers above come from a CPU run.

To regenerate this README and the comparison chart after a run: `python scripts/make_report.py`.

## Repository contents

```
DroneSafe_AI.ipynb          the full project: data → two models → evaluation → conclusion
outputs/                    figures, results.json, TFLite model (A) and Random Forest (B)
scripts/make_report.py      builds this README and outputs/model_comparison.png from results.json
scripts/conclusion.md       written conclusion included in this README
```

## Limitations

* **Camera only:** the models check what the ground is and whether obstacles are visible, not slope, wind or surface firmness.
* **One environment:** suburban houses and gardens in one region. Other terrain, weather or night needs new data.
* **Rule-based labels:** "safe" is defined by the class-fraction rule; other limits give different scores.
* **Small test set:** 60 photos from 6 flight blocks. The bootstrap intervals show how much the numbers could move.

## Citation

> Semantic Drone Dataset. Institute of Computer Graphics and Vision, Graz University of Technology. http://dronedataset.icg.tugraz.at

Free for research and teaching; the dataset may not be used commercially.
