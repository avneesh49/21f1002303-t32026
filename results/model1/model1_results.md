# Model 1 – Custom Balanced U-Net

## Experiment Summary

The first model uses a custom U-Net architecture for segmenting four types of industrial surface defects.

### Training configuration

- Input image size: 128 × 800
- Output channels: 4
- Training epochs: 8
- Batch size: 8
- Optimizer: AdamW
- Loss: Binary Cross-Entropy + Soft Dice
- Random seed: 42

### Initial results

| Evaluation | Score |
|---|---:|
| Validation score | 0.609589 |
| Kaggle public score | 0.55888 |

### Observations

The initial model achieved a validation score of 0.609589, while the public Kaggle score was 0.55888.

The difference indicates that the validation results did not fully translate to the public test data. Further investigation is needed to understand the gap.

### Further work

- Compare results with a pretrained architecture.
- Review class-wise segmentation performance.
- Evaluate threshold selection and connected-component filtering.
- Explore test-time augmentation and multi-model ensembling.

*Note: These results represent the initial experiment and may change as the model and inference pipeline are improved.*