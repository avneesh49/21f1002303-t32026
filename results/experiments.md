# Experiment log

| Date | Model / change | HONEST val (official metric) | Public LB | Note |
|---|---|---|---|---|
| Oct–Nov 2026 | Model 1 scratch U-Net, 8 epochs | 0.6096 (earlier metric code) | 0.51042 | first submission |
| Oct–Nov 2026 | Model 1 + TTA + tuned thresholds/areas | 0.6279 (earlier metric code) | 0.55888 | |
| 11 Nov | Model 2 ResNet34 U-Net v1, 8 epochs | | 0.59859 | still improving at last epoch |
| 11 Nov | Model 2 v2: EMA, warm-up+cosine, presence head, 14 epochs | 0.6796 | 0.61989 | |
| 16 Nov | Model 3 EfficientNet-B1, 28 epochs, wider threshold grid | 0.6961 | 0.64999 | defect_b predicted for the first time |
| 17 Nov | Ensemble Model 2 + Model 3 | 0.6982 | 0.64785 | weaker partner did not help |
| 17 Nov | Model 3b (seed 7) alone | | 0.64768 | |
| 17 Nov | Ensemble 3 + 3b (tuned for strict FP guess) | 0.6991 | 0.64841 | |
| 17 Nov | Same ensemble, tuned for the **official** FP formula | 0.7031 | 0.65101 | key fix: FP = 1 − mean(\|P\|/102400) |
| 18 Nov | Same ensemble from required notebook `DL-21f1002303-notebook-t32026` | 0.7028 | 0.65099 | reproduces 0.65101 (GPU noise) |
| 22 Nov | Model 1 re-run with W&B tracking | 0.6113 | | from-scratch run for the W&B comparison |
| 23 Nov | **Model 3c**: EfficientNet-B1 at **1.5× input resolution**, 20 epochs, seed 11 | **0.7143** | **0.67483** | Dice 0.575 → 0.600 |
| 25 Nov | Model 3c from required notebook `DL-21f1002303-notebook-t32026` | | 0.67484 | same checkpoint as 3c |
| 26 Nov | **Model 3d**: EfficientNet-B1 at 1.5× resolution, 28 epochs, seed 23 | 0.7256 | 0.67302 | best epoch 25; validation loss rose after ~epoch 12, score flat after ~18 (mild overfitting) |
| 30 Nov | **Model 3e**: EfficientNet-B1 at 1.5× resolution, 18 epochs, seed 37 | 0.7068 | | weaker seed (Dice 0.589); not submitted alone |
| 30 Nov | **Ensemble 3c + 3d**, 4-view TTA, tuned for the official metric | **0.7225** | **0.67950** | Dice 0.610; best public score |
| 30 Nov | Same ensemble from required notebook `DL-21f1002303-notebook-t32026` (Version 20) | 0.7225 | **0.67949** | **final submission**; reproduces 0.67950 |
| 30 Nov | Ensemble 3c + 3d + 3e | | 0.67679 | weaker third member pulled the average down |

Key lessons: (1) the false-positive term in the milestone documents is pixel-based. Tuning for a stricter
per-pair guess picked thresholds and minimum areas that were too conservative and cost foreground Dice. (2) Higher input resolution was the largest single model improvement: small and thin defects get
more pixels in the encoder, which raised foreground Dice, the 70% component of the score. (3) Ensembling helps only
when the members are about equally strong: 3c + 3d beat both single models, while adding the weaker Model 2 or
Model 3e lowered the score. (4) HONEST validation is not a perfect guide to the public score: 3d had the highest
single-model HONEST score but scored below 3c on the public leaderboard.
