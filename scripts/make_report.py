"""Build outputs/model_comparison.png and README.md from outputs/results.json.

Run from the repository root after the notebook has been executed:
    python scripts/make_report.py
The written conclusion is read from scripts/conclusion.md, so every number in the
README tables comes straight from the notebook run.
"""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'outputs'
R = json.loads((OUT / 'results.json').read_text())
A, B = R['models']['A'], R['models']['B']
COLOR = {'A': '#257de0', 'B': '#f47230'}          # categorical slots 1-2 (validated palette)
INK, INK2, GRID = '#1f1f1f', '#6b6b6b', '#e6e6e6'
BRANCH = 'claude/zealous-archimedes-ick7g7'
COLAB = f'https://colab.research.google.com/github/osamamuhammed/DroneAi/blob/{BRANCH}/DroneSafe_AI.ipynb'


def ci_of(metric, model):
    """Parse 'value [lo, hi]' from the bootstrap table."""
    row = next(r for r in R['bootstrap_A_minus_B'] if r['metric'] == metric)
    v, lo, hi = map(float, re.findall(r'-?\d+\.\d+', row[f'{model} (95% CI)'])[:3])
    return v, lo, hi


def diff_of(metric):
    row = next(r for r in R['bootstrap_A_minus_B'] if r['metric'] == metric)
    return row['A − B (95% CI)'], row['significant?']


# ---------------------------------------------------------------- comparison figure
METRICS = [('unsafe_recall', 'Unsafe recall\n(main)'), ('safe_recall', 'Safe recall\n(landing kept)'),
           ('accuracy', 'Accuracy'), ('unsafe_f1', 'Unsafe F1'), ('roc_auc', 'ROC AUC')]

plt.rcParams.update({'font.size': 10, 'axes.edgecolor': GRID, 'axes.labelcolor': INK2,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.titlecolor': INK})
fig = plt.figure(figsize=(14, 5), facecolor='white')
gs = fig.add_gridspec(1, 3, width_ratios=[3.2, 1, 1], wspace=0.35)
ax = fig.add_subplot(gs[0])
w = 0.36
for k, m in enumerate('AB'):
    for i, (key, _) in enumerate(METRICS):
        v, lo, hi = ci_of(key, m)
        x = i + (k - 0.5) * (w + 0.02)
        ax.bar(x, v, w, color=COLOR[m], edgecolor='white', linewidth=2, zorder=2,
               label=R['models'][m]['name'] if i == 0 else None)
        ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], color=INK, lw=1.2, capsize=3, zorder=3)
ax.axhline(0.95, color=INK2, ls=':', lw=1, zorder=1)
ax.text(len(METRICS) - 0.45, 0.955, 'target 0.95 (unsafe recall)', color=INK2, fontsize=8, ha='right', va='bottom')
ax.set_xticks(range(len(METRICS)), [lbl for _, lbl in METRICS])
ax.set_ylim(0, 1.05); ax.set_ylabel('test score (95% bootstrap CI)')
ax.grid(axis='y', color=GRID, zorder=0); ax.set_axisbelow(True)
for s in ['top', 'right']: ax.spines[s].set_visible(False)
ax.legend(loc='lower left', bbox_to_anchor=(0, 1.0), ncol=2, frameon=False)
ax.set_title('Test-set quality at each model\'s chosen threshold', loc='left', fontweight='bold', pad=28)

for j, (key_a, key_b, title, unit) in enumerate([
        ('tflite_mb', 'joblib_mb', 'Model size', 'MB'),
        ('ms_per_picture', 'ms_per_picture', 'Time per picture\n(96 tiles, CPU)', 'ms')]):
    a2 = fig.add_subplot(gs[j + 1])
    vals = [R['A_extra'][key_a], R['B_extra'][key_b]]
    a2.bar([0, 1], vals, 0.6, color=[COLOR['A'], COLOR['B']], edgecolor='white', linewidth=2, zorder=2)
    for x, v in zip([0, 1], vals):
        a2.text(x, v, f'{v:.1f} {unit}' if unit == 'MB' else f'{v:.0f} {unit}', ha='center', va='bottom', color=INK)
    a2.set_xticks([0, 1], ['A', 'B']); a2.set_ylim(0, max(vals) * 1.2)
    a2.grid(axis='y', color=GRID, zorder=0); a2.set_axisbelow(True)
    for s in ['top', 'right']: a2.spines[s].set_visible(False)
    a2.set_title(title, loc='left', fontweight='bold', pad=28)
fig.savefig(OUT / 'model_comparison.png', dpi=130, bbox_inches='tight', facecolor='white')
print('wrote', OUT / 'model_comparison.png')


# ---------------------------------------------------------------- README
def f3(x): return f'{x:.3f}'
def pct(x): return f'{100 * x:.1f}%'


ta, tb = A['test'], B['test']
def mark(v, ok):
    shown = f3(v) if (ok or f3(v) != '0.950') else f'{v:.4f}'   # avoid '0.950 ❌' for 0.9497
    return f'{shown} {"✅" if ok else "❌"}'

rows = [
    ('**Unsafe recall** (main metric) — unsafe tiles caught', '≥ 0.95',
     mark(ta['unsafe_recall'], ta['unsafe_recall'] >= 0.95), mark(tb['unsafe_recall'], tb['unsafe_recall'] >= 0.95), 'unsafe_recall'),
    ('Overall accuracy', '0.85 – 0.90', mark(ta['accuracy'], ta['accuracy'] >= 0.85), mark(tb['accuracy'], tb['accuracy'] >= 0.85), 'accuracy'),
    ('Unsafe precision', '—', f3(ta['unsafe_precision']), f3(tb['unsafe_precision']), None),
    ('Unsafe F1-score', '—', f3(ta['unsafe_f1']), f3(tb['unsafe_f1']), 'unsafe_f1'),
    ('Safe recall — safe tiles still offered for landing', '—', f3(ta['safe_recall']), f3(tb['safe_recall']), 'safe_recall'),
    ('Precision of "safe" — when it says safe, it is right', '—', f3(ta['safe_precision']), f3(tb['safe_precision']), None),
    ('ROC AUC (threshold-free ranking quality)', '—', f3(ta['roc_auc']), f3(tb['roc_auc']), 'roc_auc'),
    ('Unsafe tiles called safe (dangerous errors)', '—', f"{int(ta['unsafe_called_safe']):,}", f"{int(tb['unsafe_called_safe']):,}", None),
    ('Safe tiles called unsafe (lost landing spots)', '—', f"{int(ta['safe_called_unsafe']):,}", f"{int(tb['safe_called_unsafe']):,}", None),
]
metric_table = '\n'.join(
    ['| Metric (test set, chosen threshold) | Proposal target | Model A — MobileNetV2 CNN | Model B — Random Forest | A − B, 95% CI | Real difference? |',
     '|---|:---:|:---:|:---:|:---:|:---:|']
    + [f'| {n} | {t} | {a} | {b} | ' + ((' | '.join(diff_of(k))) if k else '— | —') + ' |' for n, t, a, b, k in rows])

la, lb = A['landing_on_test_photos'], B['landing_on_test_photos']
n_photos = sum(la.values())
practical_table = '\n'.join([
    '| Practical property | Model A — MobileNetV2 CNN | Model B — Random Forest |',
    '|---|:---:|:---:|',
    f"| Decision threshold on P(unsafe) (picked on validation) | {A['threshold']:.2f} | {B['threshold']:.2f} |",
    f"| Landing spot picked in a test photo is truly safe | {la.get('truly safe', 0)} / {n_photos} | {lb.get('truly safe', 0)} / {n_photos} |",
    f"| … picked an unsafe spot | {la.get('UNSAFE', 0)} | {lb.get('UNSAFE', 0)} |",
    f"| … refused to land (no safe tile found) | {la.get('no landing', 0)} | {lb.get('no landing', 0)} |",
    f"| Training time ({R['runtime']}) | {R['A_extra']['train_minutes']:.1f} min | {R['B_extra']['train_seconds']:.0f} s (+ feature extraction) |",
    f"| Model file size | {R['A_extra']['tflite_mb']:.1f} MB (TFLite, int8 weights) | {R['B_extra']['joblib_mb']:.1f} MB (joblib) |",
    f"| Time to check one full picture (96 tiles, CPU) | {R['A_extra']['ms_per_picture']:.0f} ms | {R['B_extra']['ms_per_picture']:.0f} ms |",
    '| Needs a GPU to train in reasonable time | helpful | no |',
    '| Explains its decisions | no (black box; needs Grad-CAM etc.) | partly (feature importance) |',
    '| Features | learned automatically from pixels | designed by hand (60 colour/texture/edge numbers) |',
])

tiles = R['tiles']
conclusion = (ROOT / 'scripts' / 'conclusion.md').read_text().strip()

readme = f"""# DroneSafe AI — finding safe landing spots from drone camera images

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({COLAB})

A drone that must land on its own needs to know whether the ground below is safe. This project cuts drone photos into small tiles and classifies each tile as **safe to land** or **unsafe**. It compares two methodologies on the same data:

* **Model A — deep learning:** a CNN with transfer learning (**MobileNetV2** pre-trained on ImageNet, fine-tuned).
* **Model B — classical machine learning:** a **Random Forest** on 60 hand-crafted colour, texture and edge features.

Everything (download, preprocessing, training, evaluation, figures) is in one notebook: [`DroneSafe_AI.ipynb`](DroneSafe_AI.ipynb).

---

## Results at a glance

Test set: **{tiles['test']:,} tiles from {tiles['test'] // 96} photos** never used for training or tuning ({pct(tiles['unsafe_share_test'])} unsafe). Each model's threshold was chosen on the validation set to reach ≥ 95 % unsafe recall; the test set was evaluated once.

{metric_table}

*"Real difference?" comes from 1,000 bootstrap resamples of the test photos: "yes" means the 95 % interval of A − B excludes zero.*

![Model comparison](outputs/model_comparison.png)

{practical_table}

---

## Conclusion: how the two models differ

{conclusion}

---

## Figures

### The data: Semantic Drone Dataset
400 photos (6000 × 4000 px) of houses and gardens taken 5–30 m above ground, with every pixel labelled as one of 24 classes.

![Dataset examples](outputs/dataset_examples.png)

### Tiles and the safe / unsafe rule
Each photo is cut into 96 tiles ({tiles['total']:,} tiles in total). A tile is **safe** if ≥ 90 % of it is grass, paved area, dirt or gravel, it contains no person, dog, car, bicycle or obstacle pixel, and it has ≤ 1 % of other hazards (water, roof, tree, wall, fence…).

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
| Split | by photo, in **blocks of 10 consecutive frames** so near-duplicate neighbouring frames never cross splits: 280 / 60 / 60 photos = {tiles['train']:,} / {tiles['val']:,} / {tiles['test']:,} tiles (70 / 15 / 15 %) |
| Model A | MobileNetV2 (ImageNet) + GAP + dropout + sigmoid; augmentation (flip, rotate, brightness, contrast); class weights; head training (lr 1e-3) then fine-tuning of the top ~54 layers (lr 2e-5); early stopping on validation AUC |
| Model B | 60 features: HSV histograms, RGB mean/std, LBP texture histogram, gradient/edge statistics, GLCM texture → Random Forest, 300 trees, balanced class weights |
| Threshold | highest threshold with validation unsafe recall ≥ 0.95, chosen separately for each model |
| Evaluation | test set once: unsafe recall, accuracy, precision, F1, safe recall, safe precision, confusion matrix, ROC AUC, photo-level bootstrap CIs |
| Deployment | Model A exported to TensorFlow Lite (int8 weights); Model B saved with joblib |

## How to run it

1. Click **Open in Colab** above.
2. *Runtime → Change runtime type → T4 GPU*.
3. *Runtime → Run all*. The dataset (about 3.9 GB) downloads automatically; no Kaggle account is needed.

It takes about 20–25 minutes on a Colab T4 GPU, or 45–60 minutes on CPU. Results from a different run (especially GPU vs. CPU) will differ slightly, by about ±1 point. The numbers above come from a {R['runtime']} run.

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
"""
(ROOT / 'README.md').write_text(readme)
print('wrote', ROOT / 'README.md')
