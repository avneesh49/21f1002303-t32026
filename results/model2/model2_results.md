# Model 2 – ResNet34 U-Net

## 1. Model Overview

For the second experiment, I used a ResNet34 encoder with a U-Net decoder. The encoder uses an ImageNet-pretrained architecture, while the decoder is designed to generate segmentation masks for the four defect classes.

The objective was to check whether transfer learning could improve segmentation performance compared with the custom U-Net developed in Model 1.

## 2. Training Configuration

| Parameter | Configuration |
|---|---|
| Model | ResNet34 U-Net |
| Encoder | ResNet34, ImageNet pretrained |
| Output channels | 4 |
| Input image size | 128 × 800 |
| Train-validation split | 80:20 |
| Random seed | 42 |
| Training epochs | 8 |
| Optimizer | AdamW |
| Encoder learning rate | 0.00005 |
| Decoder learning rate | 0.0003 |
| Weight decay | 0.0001 |
| Loss function | BCE + Soft Dice |
| Mixed precision | Enabled |

## 3. Validation Results

The best saved checkpoint was from epoch 6. I loaded the saved weights separately and reran the validation evaluation to confirm that the reported results were reproducible.

| Metric | Result |
|---|---:|
| Foreground Dice | 0.529298 |
| False Positive Score | 0.998541 |
| Empty Accuracy | 0.932638 |
| Best global threshold | 0.60 |
| Global official score | 0.663481 |
| Class-tuned official score | **0.665428** |

## 4. Class-wise Thresholds

The following thresholds were selected for the four defect classes:

| Defect Class | Threshold |
|---|---:|
| defect_a | 0.30 |
| defect_b | 0.05 |
| defect_c | 0.50 |
| defect_d | 0.80 |

Using individual thresholds for each class gave a slightly better validation score than using one common threshold.

## 5. Checkpoint Verification

The trained checkpoint was saved and uploaded as a private Kaggle dataset. I restored it in a separate notebook session without running the training process again.

The following checks were completed successfully:

- Model architecture and saved weights loaded successfully.
- Predictions were generated on the GPU.
- Output dimensions matched the four defect classes.
- All prediction probabilities were finite and within the expected range.
- The validation scores matched the values saved in the checkpoint.

## 6. Experiment Observation

Compared with the first custom U-Net experiment, the ResNet34 U-Net produced a stronger validation result. The pretrained encoder helped provide a useful starting point for feature extraction.

The class-specific thresholds also gave a small improvement over the global threshold. I will use these results as the Model 2 baseline while evaluating the third model and comparing all three approaches using the same evaluation metric.

**Note:** The validation score is not the same as the Kaggle public leaderboard score. The final competition performance will be recorded separately after submission.


### Kaggle Competition Result

The first submission using the saved epoch-6
ResNet34 U-Net checkpoint achieved a public
leaderboard score of 0.59859.

The score is below the target of 0.65, so
further experiments will focus on improving
class-wise predictions and generalisation.

The existing checkpoint and submission results
will be retained as the baseline for comparison.