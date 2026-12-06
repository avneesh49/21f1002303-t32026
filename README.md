# 21f1002303-t32026

# SurfaceGuard AI – Industrial Surface Anomaly Segmentation

**Deep Learning & Gen AI – September 2026 Term**

- **Name:** Avneesh Singh · **Roll no:** 21f1002303
- **Kaggle notebook:** `DL-21f1002303-notebook-t32026` (shared with `dlgenaiproject`)
- **W&B project:** [`21f1002303-t32026`](https://wandb.ai/avneesh49-iitmaana/21f1002303-t32026)
- **Best public leaderboard score:** **0.67950** (cutoff 0.65)
- **Final submission:** `DL-21f1002303-notebook-t32026` (Version 20), ensemble of Model 3c + Model 3d (EfficientNet-B1 U-Net at 1.5× input resolution): **0.67949**
- **Live demo (Hugging Face Space):** https://huggingface.co/spaces/Avneesh49/surfaceguard-ai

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
| Annotation format | Run-Length Encoding (RLE), column-major, 1-based |

The RLE annotations are converted into pixel-level masks for model training and evaluation. All models use the same stratified 80/20 split (stratified by defect combination, seed 42): 9,114 training and 2,279 validation images.

## 3. Evaluation Metric

The competition score combines three components:

- Foreground Dice: 70% (mean Dice over image–class pairs that contain a defect)
- False Positive Score: 20% — `1 − mean(|P| / 102,400)` over empty pairs
- Empty Accuracy: 10% — share of empty pairs predicted completely empty

The exact False Positive formula comes from the Milestone 4 and 5 documents. My earlier tuning used a stricter per-pair interpretation, which chose thresholds and minimum areas that were too conservative. Switching the tuning to the official formula is what took the ensemble over the cutoff (see Section 8).

## 4. Model Development

| Model | Architecture | Type | Validation (honest, official metric) | Kaggle public |
|---|---|---|---:|---:|
| Model 1 | Custom U-Net | From scratch | 0.6096 (earlier metric code) | 0.55888 |
| Model 2 | ResNet34 U-Net | ImageNet-pretrained encoder | 0.6796 | 0.61989 |
| Model 3 | EfficientNet-B1 U-Net | ImageNet-pretrained encoder | 0.6961 | 0.64999 |
| Model 3b | EfficientNet-B1 U-Net, seed 7 | ImageNet-pretrained encoder | — | 0.64768 |
| Ensemble | Model 3 + 3b, 4-view TTA, tuned post-processing | Ensemble | 0.7031 | 0.65101 |
| Model 3c | EfficientNet-B1 U-Net, **1.5× input resolution**, 20 epochs | ImageNet-pretrained encoder | 0.7143 | 0.67483 |
| Model 3d | EfficientNet-B1 U-Net, 1.5× resolution, 28 epochs | ImageNet-pretrained encoder | 0.7256 | 0.67302 |
| Model 3e | EfficientNet-B1 U-Net, 1.5× resolution, 18 epochs | ImageNet-pretrained encoder | 0.7068 | — |
| **Final ensemble** | **Model 3c + 3d**, 4-view TTA, tuned post-processing | Ensemble | **0.7225** | **0.67950** |

## 5. Model 1 – Custom U-Net

The first implementation uses a custom U-Net architecture with four output channels, one for each defect category.

The model was trained for eight epochs using a combination of Binary Cross-Entropy and Soft Dice loss.

| Metric | Score |
|---|---:|
| Validation score | 0.609589 |
| Kaggle public score | 0.55888 |

Re-run with W&B tracking (`notebooks/01b_model1_custom_unet_wandb.ipynb`): best validation score 0.6113 at epoch 8.

## 6. Model 2 – ResNet34 U-Net

For the second experiment, I used a ResNet34 encoder with a U-Net decoder. The encoder uses ImageNet-pretrained weights, providing a different starting point for feature extraction compared with the custom architecture in Model 1.

**Version 1** was trained for eight epochs using BCE and Soft Dice loss, with separate learning rates for the encoder and decoder. The best checkpoint was from epoch 6 (class-tuned validation score 0.665428) and scored **0.59859** on Kaggle. The validation curve was still rising at the last epoch, so the model was under-trained.

**Version 2** added an image-level "defect present" head (used to blank out empty predictions), linear warm-up + cosine learning-rate schedule, EMA weights, AMP and early stopping, and trained for 14 epochs. Kaggle public score: **0.61989**.

## 7. Model 3 – EfficientNet-B1 U-Net

The third model keeps the same decoder, losses and post-processing as Model 2 but replaces the encoder with an ImageNet-pretrained EfficientNet-B1, so the comparison isolates the effect of the encoder. Trained for 28 epochs (best epoch 21), with a wider threshold search that let the rare `defect_b` class be predicted for the first time.

Kaggle public score: **0.64999**. A second run with a different seed (Model 3b) scored 0.64768.

**Model 3c** keeps the same architecture but upsamples each image 1.5× inside the network (128×800 → 192×1200) before the encoder, so thin and small defects cover more pixels in the feature maps; the output masks stay 128×800. Trained for 20 epochs (seed 11) and tuned for the official metric. Foreground Dice rose from 0.575 to 0.600 and the honest validation score from 0.6961 to **0.7143**. Kaggle public score: **0.67483**.

**Model 3d** is the same 1.5× model trained for 28 epochs with seed 23. Its honest validation score was higher (0.7256), but the public score was lower (0.67302): validation loss started rising after about epoch 12 and the score flattened after about epoch 18, a sign of mild overfitting.

**Model 3e** (18 epochs, seed 37) was a third seed for the ensemble. It came out weaker (honest 0.7068, Dice 0.589).

## 8. Post-processing and Final Ensemble

Pipeline order: 4-view flip TTA (each flip inverted before averaging) → probability averaging across models → per-class threshold → minimum connected-component area (8-connectivity) → image-level presence gate → RLE.

Thresholds, minimum areas and gates are tuned per class on the validation set. To avoid over-trusting a tuned number, I also report an **honest** score: tune on one half of the validation images and score on the other half.

| Configuration | Honest validation | Kaggle public |
|---|---:|---:|
| Ensemble Model 2 + Model 3 | 0.6982 | 0.64785 |
| Ensemble Model 3 + 3b, tuned for strict FP guess | 0.6991 | 0.64841 |
| Ensemble Model 3 + 3b, tuned for the **official** FP formula | 0.7031 | 0.65101 |
| Model 3c alone (1.5× resolution) | 0.7143 | 0.67483 |
| Ensemble 3c + 3d + 3e | — | 0.67679 |
| **Ensemble 3c + 3d (final)** | **0.7225** | **0.67950** |

The final ensemble beat both of its members on the public leaderboard. Adding the weaker Model 3e lowered the score, in the same way Model 2 lowered Model 3 earlier: averaging helps only when the models are about equally strong.

## 9. Experiment Tracking

Weights & Biases is used to record training runs, configurations and validation metrics (official score, foreground Dice, empty accuracy, pixel F1, presence accuracy and presence F1), so the models can be compared on common metrics.

W&B project: `21f1002303-t32026`. The full experiment history is in [`results/experiments.md`](results/experiments.md).

W&B comparison report (Model 1 scratch vs Model 2 ResNet34 vs Model 3 EfficientNet-B1 on official score, Dice, pixel F1 and presence accuracy/F1): [Model comparison: scratch vs pretrained encoders](https://forge.coreweave.com/wandb/avneesh49-iitmaana/21f1002303-t32026/reports/Model-comparison-scratch-vs-pretrained-encoders--VmlldzoxODM0ODg2Mw)

## 10. Repository Structure

```text
21f1002303-t32026/
│
├── notebooks/        Kaggle notebooks (Model 1, Model 2, Model 3 variants, ensembles, final notebook)
├── src/
│   ├── config.py     settings and model configurations
│   ├── utils.py      RLE, dataset, models, metric, post-processing, loss, EMA, validation
│   ├── train.py      training script (W&B logging)
│   └── inference.py  TTA + ensemble + tuning + submission.csv
├── deployment/       Gradio app for the Hugging Face Space (app.py, model.py, requirements.txt)
├── configs/          model configurations
├── results/          per-model results and experiment log
├── requirements.txt
├── .gitignore
└── README.md
```

Model weights are not stored in git; they are kept in the Kaggle notebook outputs.

## 11. Setup and Usage

```bash
pip install -r requirements.txt
# Attach the Kaggle competition data (or set DATA_ROOT to a folder with train.csv, sample_submission.csv and the images)
python src/train.py --model model3 --debug        # quick smoke test
python src/train.py --model model3                # train Model 3
python src/train.py --model model3b               # second seed
python src/inference.py --ckpts best_model3_effnet_b1_unet.pt best_model3b_effnet_b1_unet.pt
```

The final submission (Model 3c + 3d at 1.5× resolution) was produced on Kaggle with `notebooks/dl-21f1002303-notebook-t32026.ipynb`, using the outputs of the Model 3c and Model 3d training notebooks as inputs. `notebooks/05f_ensemble_3c_3d_3e.ipynb` is the first run of the same ensemble (public 0.67950); its loader also recognises Model 3e, but the saved run had only 3c and 3d attached (`models in ensemble: 2`).

## 12. Deployment

The final model is deployed as a Gradio app on a Hugging Face Space: **https://huggingface.co/spaces/Avneesh49/surfaceguard-ai**

- Upload a surface image and click **Find defects**. The app shows the predicted masks over the image (one colour per class), a per-class table (found or not, pixel area, presence and pixel probabilities) and the masks as RLE in the competition format.
- It runs the same pipeline as the final Kaggle notebook: Model 3c + Model 3d checkpoints, optional 4-view flip TTA, probability averaging, and the per-class threshold, minimum area and presence gate tuned on the validation split.
- Images of any size are resized to 128 × 800 first.
- The Space runs on ZeroGPU (free tier): `predict()` is decorated with `@spaces.GPU`, so a GPU is attached only while a prediction runs. Without the `spaces` package the app falls back to CPU.
- Code: [`deployment/`](deployment/). The two checkpoint files are uploaded to the Space only, not to git.

## 13. Current Progress

- [x] GitHub repository created and configured
- [x] Model 1 (custom U-Net) training, validation and Kaggle submission
- [x] Model 2 (ResNet34 U-Net) training, validation and Kaggle submission
- [x] Model 3 (EfficientNet-B1 U-Net) training and Kaggle submission
- [x] Threshold selection, area filtering, presence gating and TTA
- [x] Model ensembling
- [x] Kaggle public score above the 0.65 cutoff (0.65101)
- [x] Higher input resolution (Model 3c): public score 0.67484
- [x] Complete W&B comparison of all three models
- [x] Final ensemble of Model 3c + 3d: public score 0.67950
- [x] Deployment: Gradio app on a Hugging Face Space
- [ ] Project report and viva preparation

## 14. Use of AI Assistance

AI assistants were used for debugging, code structuring and the deployment app. All experiments were run, checked and analysed by me.
