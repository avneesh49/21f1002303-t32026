\# 21f1002303-t32026



\# SurfaceGuard AI – Industrial Surface Anomaly Segmentation



\*\*Deep Learning \& Gen AI – September 2026 Term\*\*



\## 1. About the Project



SurfaceGuard AI is my project for detecting and locating defects on industrial surfaces using computer vision and deep learning.



The objective is to build a model that can identify different types of surface defects and mark the affected pixels in an image. This is a segmentation problem, so the model needs to do more than simply classify an image as defective or defect-free.



\## 2. Dataset



The project uses the Industrial Surface Defect Detection dataset provided through the Kaggle competition.



The training data contains 11,393 images, with annotations provided for four defect categories.



| Property | Details |

|---|---|

| Image dimensions | 128 × 800 |

| Number of training images | 11,393 |

| Annotation rows | 45,572 |

| Defect categories | defect\_a, defect\_b, defect\_c, defect\_d |

| Annotation format | Run-Length Encoding (RLE) |



The RLE annotations are converted into pixel-level masks for model training and evaluation.



\## 3. Model Development



I plan to train and compare three different deep learning models. This will help me understand how different architectures perform on the same dataset.



| Model | Architecture | Current status |

|---|---|---|

| Model 1 | Custom U-Net | Training completed |

| Model 2 | ResNet34 U-Net | Planned |

| Model 3 | Additional architecture | Planned |



The models will use a common validation split and evaluation approach wherever possible so that their results can be compared fairly.



\## 4. Initial Results – Model 1



The first implementation uses a custom U-Net architecture with four output channels, one for each defect category.



The model was trained for eight epochs using a combination of Binary Cross-Entropy and Soft Dice loss.



Initial results:



| Metric | Score |

|---|---:|

| Validation score | 0.609589 |

| Kaggle public score | 0.55888 |



There is a difference between the validation and public leaderboard scores. I will investigate this further while working on the next models and improving the inference pipeline.



\## 5. Evaluation Metric



The competition score combines three components:



\- Foreground Dice: 70%

\- False Positive Score: 20%

\- Empty Accuracy: 10%



The current target is to achieve a Kaggle score of at least 0.65.



\## 6. Experiment Tracking



Weights \& Biases (W\&B) will be used to record training experiments, model configurations and validation metrics.



The intention is to maintain separate experiment runs for each architecture and compare their performance using common metrics.



\## 7. Repository Structure



```text

21f1002303-t32026/

│

├── notebooks/

│   ├── 01\_model1\_custom\_unet.ipynb

│   ├── 02\_model2\_resnet34\_unet.ipynb

│   └── 03\_model3\_additional\_architecture.ipynb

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



\## 8. Current Progress



\- \[x] GitHub repository created and configured

\- \[x] Initial custom U-Net implementation

\- \[x] Model 1 training and validation

\- \[x] Initial Kaggle submission

\- \[ ] W\&B experiment tracking

\- \[ ] ResNet34 U-Net implementation

\- \[ ] Third model implementation

\- \[ ] Model comparison and performance improvement

\- \[ ] Test-time augmentation and model ensembling

\- \[ ] Final Kaggle submission

\- \[ ] Project report and viva preparation



\## 9. Next Steps



The next stage is to implement a pretrained architecture and compare its results with the custom U-Net. After that, I will work on a third model and explore ways to improve the final predictions through better threshold selection, post-processing and ensembling.



The focus throughout the project is to understand the models, evaluate their actual performance and maintain a record of the experiments.

