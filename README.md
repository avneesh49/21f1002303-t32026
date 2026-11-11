# 21f1002303-t32026

# SurfaceGuard AI – Industrial Surface Anomaly Segmentation

**Deep Learning & Gen AI – September 2026 Term**

## 1. About the Project

SurfaceGuard AI is my project for detecting and locating defects on industrial surfaces using computer vision and deep learning.

The objective is to build models that can identify different types of surface defects and mark the affected pixels in an image. Since this is a segmentation problem, the models need to do more than classify an image as defective or defect-free.

## 2. Dataset

The project uses the Industrial Surface Defect Detection dataset provided through the Kaggle competition.

The training data contains 11,393 images, with annotations provided for four defect categories.

| Property | Details |
|---|---|
| Image dimensions | 128 × 800 |
| Number of training images | 11,393 |
| Annotation rows | 45,572 |
| Defect categories | defect_a, defect_b, defect_c, defect_d |
| Annotation format | Run-Length Encoding (RLE) |

The RLE annotations are converted into pixel-level masks for model training and evaluation.

## 3. Model Development

I am developing and comparing three different deep learning models to understand how different architectures perform on the same dataset.

| Model | Architecture | Current status |
|---|---|---|
| Model 1 | Custom U-Net | Training and initial Kaggle evaluation completed |
| Model 2 | ResNet34 U-Net | Training and validation completed |
| Model 3 | Additional architecture | Yet to be implemented |

The models use the same training and validation split (where applicable) to make the comparison more meaningful.

## 4. Model 1 – Custom U-Net

The first implementation uses a custom U-Net architecture with four output channels, one for each defect category.

The model was trained for eight epochs using a combination of Binary Cross-Entropy and Soft Dice loss.

Initial results:

| Metric | Score |
|---|---:|
| Validation score | 0.609589 |
| Kaggle public score | 0.55888 |

There is a difference between the validation and public leaderboard scores. This is something I will keep in mind while improving the inference pipeline and evaluating the remaining models.

## 5. Model 2 – ResNet34 U-Net

For the second experiment, I used a ResNet34 encoder with a U-Net decoder. The encoder uses ImageNet-pretrained weights, providing a different starting point for feature extraction compared with the custom architecture in Model 1.

The model was trained for eight epochs using BCE and Soft Dice loss, with separate learning rates for the encoder and decoder.

The best saved checkpoint was from epoch 6. I restored the checkpoint in a separate session and repeated the validation evaluation to confirm the results.

**Validation results:**

| Metric | Score |
|---|---:|
| Foreground Dice | 0.529298 |
| False Positive Score | 0.998541 |
| Empty Accuracy | 0.932638 |
| Best global threshold | 0.60 |
| Global official score | 0.663481 |
| Class-tuned official score | **0.665428** |

Class-specific thresholds used:

| Defect class | Threshold |
|---|---:|
| defect_a | 0.30 |
| defect_b | 0.05 |
| defect_c | 0.50 |
| defect_d | 0.80 |

Using separate thresholds for each class gave a small improvement over using one common threshold.

The checkpoint was saved separately and uploaded as a private Kaggle dataset. The validation results were reproduced successfully without retraining the model.

The Kaggle public score for Model 2 will be recorded separately after submission.

## 6. Evaluation Metric

The competition score combines three components:

- Foreground Dice: 70%
- False Positive Score: 20%
- Empty Accuracy: 10%

The current target is to achieve a Kaggle public score of at least 0.65.

Validation scores and Kaggle public leaderboard scores are tracked separately.

## 7. Experiment Tracking

Weights & Biases (W&B) is being used to record training experiments, model configurations and validation metrics.

The intention is to maintain separate experiment runs for each architecture and compare their performance using common metrics.

W&B project: `21f1002303-t32026`

## 8. Repository Structure

```text
21f1002303-t32026/
│
├── notebooks/
│   ├── 01_model1_custom_unet.ipynb
│   ├── 02_model2_resnet34_unet.ipynb
│   └── 03_model3_additional_architecture.ipynb
│
├── scripts/
│   └── models/
│
├── configs/
│
├── results/
│   ├── model1/
│   ├── model2/
│   ├── model3/
│   └── plots/
│
├── reports/
├── docs/
├── .gitignore
└── README.md
```

## 9. Current Progress

- [x] GitHub repository created and configured
- [x] Initial custom U-Net implementation
- [x] Model 1 training and validation
- [x] Initial Model 1 Kaggle submission
- [x] ResNet34 U-Net implementation
- [x] Model 2 training and checkpoint creation
- [x] Model 2 validation and checkpoint verification
- [x] Model 2 results documented
- [x] Model 2 experiment results committed to GitHub
- [ ] Complete W&B experiment tracking and model comparison
- [ ] Third model implementation
- [ ] Compare all three models using common metrics
- [ ] Improve final predictions through threshold selection and post-processing
- [ ] Test-time augmentation and model ensembling
- [ ] Final Kaggle submission
- [ ] Project report and viva preparation

## 10. Next Steps

The next stage is to implement the third architecture and evaluate it using the same validation approach.

Once all three models are ready, I will compare their performance and decide which approach gives the best results. I also plan to explore improvements in threshold selection, post-processing and ensembling.

The focus throughout the project is to understand the models, evaluate their actual performance and maintain a record of the experiments.