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
| 17 Nov | Same ensemble, tuned for the **official** FP formula | **0.7031** | **0.65101** | key fix: FP = 1 − mean(\|P\|/102400) |

Key lesson: the false-positive term in the milestone documents is pixel-based. Tuning for a stricter
per-pair guess picked thresholds and minimum areas that were too conservative and cost foreground Dice.
