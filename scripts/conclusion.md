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
