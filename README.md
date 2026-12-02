# DroneSafe AI — finding safe landing spots from drone camera images

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/osamamuhammed/DroneAi/blob/claude/zealous-archimedes-ick7g7/DroneSafe_AI.ipynb)

A drone that must land on its own needs to know whether the ground below is safe. This project cuts drone photos into small tiles and classifies each tile as **safe to land** or **unsafe**. It compares two methodologies on the same data:

* **Model A — deep learning:** a CNN with transfer learning (**MobileNetV2** pre-trained on ImageNet, fine-tuned).
* **Model B — classical machine learning:** a **Random Forest** on 60 hand-crafted colour, texture and edge features.

Everything (download, preprocessing, training, evaluation, figures) is in one notebook: [`DroneSafe_AI.ipynb`](DroneSafe_AI.ipynb).

---

## Results

> ⏳ **Training run in progress.** The comparison table, comparison chart, confusion matrices, ROC curves, case-study landing maps and the written conclusion will be added here when the full run finishes.

| Metric (test set) | Proposal target | Model A — MobileNetV2 CNN | Model B — Random Forest |
|---|:---:|:---:|:---:|
| **Unsafe recall** (main metric) | ≥ 0.95 | pending | pending |
| Overall accuracy | 0.85 – 0.90 | pending | pending |
| Unsafe precision / F1-score | — | pending | pending |
| Safe recall (landing area kept) | — | pending | pending |
| Confusion matrix, ROC AUC | — | pending | pending |
| Model size, time per picture | — | pending | pending |

---

## The two methodologies

| | **Model A — deep learning** | **Model B — classical machine learning** |
|---|---|---|
| Idea | A CNN **learns its own features** from pixels | A person **designs the features**; a classifier learns from them |
| Algorithm | MobileNetV2 (ImageNet) + fine-tuning | Random Forest, 300 trees |
| Input | 128 × 128 RGB tile | 60 numbers per tile: HSV colour histograms, RGB mean/std, LBP texture, edge statistics, GLCM texture |
| Hardware | GPU helps | CPU only |
| Explainability | black box | feature importance |

**Fair comparison:** both models use the same tiles and labels, the same split, the same threshold rule (validation unsafe recall ≥ 95 %) and the same single test evaluation.

---

## The data: Semantic Drone Dataset
400 photos (6000 × 4000 px) of houses and gardens taken 5–30 m above ground, with every pixel labelled as one of 24 classes.

![Dataset examples](outputs/dataset_examples.png)

## Tiles and the safe / unsafe rule
Each photo is cut into 96 tiles (38,400 tiles in total). A tile is **safe** if ≥ 90 % of it is grass, paved area, dirt or gravel, it contains no person, dog, car, bicycle or obstacle pixel, and it has ≤ 1 % of other hazards (water, roof, tree, wall, fence…). Everything else is **unsafe**.

![Tile examples](outputs/tile_examples.png)

---

## Method

| Step | What was done |
|---|---|
| Dataset | [Semantic Drone Dataset](http://dronedataset.icg.tugraz.at), Graz University of Technology: 400 images with 24-class pixel labels (Kaggle mirror `bulentsiyah/semantic-drone-dataset`) |
| Tiles | photo decoded at 1/4 scale → 12 × 8 grid of 125 px tiles → resized to 128 × 128 |
| Labels | the safe / unsafe rule above. **Unsafe = positive class** |
| Split | by photo, in **blocks of 10 consecutive frames** so near-duplicate neighbouring frames never cross splits: 280 / 60 / 60 photos (70 / 15 / 15 %) |
| Model A | MobileNetV2 + GAP + dropout + sigmoid; augmentation (flip, rotate, brightness, contrast); class weights; head training (lr 1e-3) then fine-tuning of the top ~54 layers (lr 2e-5); early stopping on validation AUC |
| Model B | 60 hand-crafted features → Random Forest, 300 trees, balanced class weights |
| Threshold | highest threshold with validation unsafe recall ≥ 0.95, chosen separately for each model |
| Evaluation | test set once: unsafe recall, accuracy, precision, F1, safe recall, confusion matrix, ROC AUC, photo-level bootstrap confidence intervals |
| Deployment | Model A exported to TensorFlow Lite (int8 weights); Model B saved with joblib |

## How to run it

1. Click **Open in Colab** above.
2. *Runtime → Change runtime type → T4 GPU*.
3. *Runtime → Run all*. The dataset (about 3.9 GB) downloads automatically; no Kaggle account is needed.

It takes about 20–25 minutes on a Colab T4 GPU, or 45–60 minutes on CPU.

## Limitations

* **Camera only:** the models check what the ground is and whether obstacles are visible, not slope, wind or surface firmness.
* **One environment:** suburban houses and gardens in one region. Other terrain, weather or night needs new data.
* **Rule-based labels:** "safe" is defined by the class-fraction rule; other limits give different scores.

## Citation

> Semantic Drone Dataset. Institute of Computer Graphics and Vision, Graz University of Technology. http://dronedataset.icg.tugraz.at

Free for research and teaching; the dataset may not be used commercially.
