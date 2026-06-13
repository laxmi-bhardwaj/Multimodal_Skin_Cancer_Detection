# Multimodal Skin Cancer Detection

This project builds a multimodal deep learning pipeline for skin cancer classification using the HAM10000 dataset. The notebook combines image features from dermatoscopic skin lesion images with tabular metadata such as sex, age, and lesion localization to improve classification performance.

## Dataset

The project uses the Skin Cancer MNIST: HAM10000 dataset from Kaggle.

- Dataset name: Skin Cancer MNIST: HAM10000
- Source: Kaggle
- Task: Multi-class skin lesion classification
- Classes: Different diagnostic categories such as akiec, bcc, bkl, df, nv, vasc, and mel

## Project Structure

- notebook/code.ipynb - Main training and evaluation notebook
- data/ - Folder for datasets or processed files
- model/ - Folder for trained models or saved checkpoints

## What the Notebook Does

1. Loads the HAM10000 metadata CSV.
2. Preprocesses categorical and numeric metadata.
3. Builds image file paths for each lesion.
4. Loads and preprocesses dermatoscopic images.
5. Encodes labels for multi-class classification.
6. Builds a multimodal model using:
   - image features from a ResNet50V2 backbone
   - metadata features from tabular input
7. Trains the model and evaluates performance with metrics such as accuracy, confusion matrix, and ROC curves.

## Requirements

Install the following Python packages before running the notebook:

```bash
pip install tensorflow keras numpy pandas scikit-learn matplotlib seaborn tqdm
```

## Usage

1. Open the notebook in [notebook/code.ipynb](notebook/code.ipynb).
2. Make sure the dataset is available in the expected Kaggle input directory or update the paths accordingly.
3. Run the cells in order.

## Results 

The multimodal model achieved an overall accuracy of about 59%, with strong performance on the majority class and weaker results on several minority classes. The weighted F1-score was approximately 0.60, showing that the model can identify common lesions more effectively than rare ones.

## Why Accuracy Is Low

The dataset has a class imbalance problem: some lesion types have many more images than others, while some classes have relatively few examples. This makes it harder for the model to learn minority classes well, which lowers overall accuracy and especially harms recall and F1-score for underrepresented lesions. In addition, the training was run for only a small number of epochs, so the model may not have had enough time to fully converge. Increasing the number of epochs and using more balanced or augmented data could improve performance.

## Notes

- The notebook is designed for a Kaggle-style environment where the dataset is mounted at /kaggle/input.
- If you are running it locally, update the dataset paths to match your folder structure.
- Training may take time depending on your hardware and the size of the dataset.

## Goal

The goal of this project is to explore and demonstrate how combining image data with patient metadata can support automated skin cancer detection.
