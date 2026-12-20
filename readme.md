# Multimodal Skin Cancer Detection

A multimodal deep-learning project for classifying dermatoscopic skin lesions from the HAM10000 dataset. The system combines lesion images with patient metadata (age, sex, and localization) and compares ConvNeXt-Tiny and EfficientNetV2-S image backbones with a metadata MLP.

## Dataset

- Dataset: [Skin Cancer MNIST: HAM10000](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000)
- Images: Dermatoscopic photographs
- Metadata: Age, sex, lesion location, and diagnosis
- Classes: `akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`
- Task: Seven-class skin-lesion classification

## Notebooks

- [nb_code_conv_next.ipynb](notebook/nb_code_conv_next.ipynb) - Comparative ConvNeXt-Tiny and EfficientNetV2-S implementation with aspect-ratio-preserving preprocessing, test-time augmentation, class weighting, and optional validation-fitted class-bias calibration.
- [nb_code_ensemble.ipynb](notebook/nb_code_ensemble.ipynb) - Maximum-accuracy ensemble workflow. It trains EfficientNetV2-S and reuses or trains ConvNeXt-Tiny, then averages model probabilities and evaluates the final ensemble.

## Method

1. Download HAM10000 with `kagglehub`.
2. Map every `image_id` to its JPEG file and remove missing mappings.
3. Encode metadata:
   - median-filled, scaled age plus a missing-age flag
   - one-hot sex and lesion localization
4. Split data by `lesion_id` with stratified group cross-validation to reduce patient-level leakage.
5. Cache images as `uint8`, preserve the 3:4 aspect ratio, and resize to `240 x 320`.
6. Apply GPU-side augmentation and test-time augmentation using horizontal/vertical flips.
7. Train two-stage multimodal models:
   - frozen-backbone classification head warm-up
   - AdamW fine-tuning of the backbone and fusion head
8. Select weights using validation accuracy or balanced accuracy and save predictions for ensembling.
9. Average backbone probabilities and evaluate on the held-out test set.

## Ensemble Results

The saved `nb_code_ensemble.ipynb` run reports the following held-out test metrics:

| Model | Validation Accuracy | Test Accuracy | Balanced Test Accuracy | Macro F1 |
|---|---:|---:|---:|---:|
| ConvNeXt-Tiny | 82.87% | 84.48% | 73.03% | - |
| EfficientNetV2-S | 86.83% | 86.49% | 72.83% | - |
| Probability ensemble | Not recorded | 86.69% | 74.09% | 75.59% |

The probability ensemble's validation accuracy is not explicitly reported by the saved ensemble notebook. Its test accuracy is `86.69%`.

Final ensemble accuracy has a bootstrap 95% confidence interval of approximately `0.846-0.888`, with balanced accuracy approximately `0.679-0.793`.

These values come from the notebook's recorded run and may vary with runtime, environment, or retraining.

## Project Structure

```text
.
|-- readme.md
|-- data/
|-- model/
|-- notebook/
|   |-- nb_code_conv_next.ipynb
|   `-- nb_code_ensemble.ipynb
```

The notebook saves trained `.keras` models, NumPy validation/test probabilities, plots, and an `ensemble_manifest.json` under its configured model directory. It can also back up these artifacts to Google Drive in Colab.

## Requirements

A GPU runtime is strongly recommended. The ensemble notebook describes roughly 75 minutes for one EfficientNet run on a T4.

```bash
pip install -q kagglehub tensorflow numpy pandas matplotlib seaborn scikit-learn scipy
```

For Google Colab, TensorFlow and the standard scientific Python packages are normally available. The notebook also requires access to the HAM10000 Kaggle dataset through `kagglehub` or a compatible local dataset copy.

## Usage

1. Open [notebook/nb_code_ensemble.ipynb](notebook/nb_code_ensemble.ipynb) in Google Colab or Jupyter with TensorFlow GPU support.
2. Run setup and dataset-download cells in order.
3. Optionally mount Google Drive before training to preserve large checkpoints and predictions.
4. Adjust the image size and training epochs in the configuration cell if the GPU memory or runtime is limited.
5. Run the remaining cells to train, ensemble, and evaluate the models.

For a broader comparison of two backbones and validation-fitted class-bias calibration, use [notebook/nb_code_conv_next.ipynb](notebook/nb_code_conv_next.ipynb).

## Implementation Notes

- Plain probability averaging is used by the ensemble notebook for maximum accuracy.
- Class-bias calibration is an option in the comparative notebook. It shifts decisions toward minority classes and can improve balanced accuracy at the cost of overall accuracy.
- Splitting by `lesion_id` prevents images from the same lesion from appearing in both train and test partitions.
- Artifact paths, image paths, and Kaggle downloads may need updating for a local environment.
- The ensemble notebook reuses cached ConvNeXt predictions when available; otherwise it trains a second EfficientNetV2-S with a different seed.
