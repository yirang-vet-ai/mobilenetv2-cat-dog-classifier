<img src="cover.png" width="70%">

# Cat vs Dog Image Classifier

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)]
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15%2B-orange)]
[![Maintained](https://img.shields.io/badge/maintained-yes-brightgreen)]

Python project for training a cat-vs-dog image classifier from folder-based raw image data, evaluating the model, visualizing performance, and predicting a new image.
This project is not a simple model training script, but a full end-to-end deep learning pipeline including data preprocessing, training, evaluation, visualization, and real-world inference.
This project implements a deep learning-based image classification pipeline using MobileNetV2 (CNN) to classify cat and dog images with high accuracy.

Author: Yirang Jung  
License: Apache License 2.0

## Overview

This repository trains a binary image classification model using TensorFlow and MobileNetV2 transfer learning.

The script:
- loads cat and dog images from local folders,
- splits them into train, validation, and test sets,
- applies basic augmentation,
- trains a classifier,
- saves the best model,
- evaluates test performance,
- visualizes training history, confusion matrix, and Receiver Operating Characteristic (ROC) curve,
- displays sample predictions,
- predicts a new external image.

## Repository Structure

```text
cat-dog-image-classifier/
├─ raw_data/
│  ├─ cat/
│  ├─ cat1/
│  ├─ cat2/
│  ├─ dog/
│  ├─ dog2/
│  └─ dog3/
├─ outputs/
│  └─ .gitkeep
├─ train_cat_dog_from_raw_data_and_predict_viz_final.py
├─ requirements.txt
├─ pyproject.toml
├─ MANIFEST.in
├─ .gitignore
├─ LICENSE
├─ NOTICE
├─ CONTRIBUTING.md
├─ CODE_OF_CONDUCT.md
├─ CHANGELOG.md
└─ README.md
```

## Features

- Folder-based image loading
- Automatic dataset split into train, validation, and test sets
- MobileNetV2 transfer learning
- Data augmentation for improved robustness
- Best-model checkpoint saving
- Accuracy, loss, and Area Under the Curve (AUC) tracking
- Confusion matrix visualization
- Receiver Operating Characteristic (ROC) curve visualization
- Random test-sample prediction display
- Single-image prediction popup

## Requirements

- Python 3.10 or later recommended
- TensorFlow
- NumPy
- Matplotlib

Install dependencies:

```bash
pip install -r requirements.txt
```

## Input Data Format

Create a `raw_data` folder and place images in one or more of the following folders:

```text
raw_data/
├─ cat/
├─ cat1/
├─ cat2/
├─ dog/
├─ dog2/
└─ dog3/
```

Supported image formats:
- `.jpg`
- `.jpeg`
- `.png`
- `.webp`
- `.bmp`

At least one cat folder and one dog folder containing valid image files are required.

## How to Run

```bash
python train_cat_dog_from_raw_data_and_predict_viz_final.py
```

## Main Workflow

1. Detect the dataset root automatically
2. Collect cat and dog image files
3. Shuffle and split the dataset into train, validation, and test sets
4. Build a MobileNetV2-based binary classifier
5. Train the model with checkpoint and early stopping callbacks
6. Save the best model as `cat_dog_best.keras`
7. Evaluate model performance on the test set
8. Plot training history, confusion matrix, and ROC curve
9. Display sample predictions
10. Predict one external image if `NEW_IMAGE_PATH` exists

## Output Files

After training, the main output is:

```text
cat_dog_best.keras
```

The script also generates visualization windows for:
- training accuracy
- training loss
- Area Under the Curve (AUC)
- confusion matrix
- Receiver Operating Characteristic (ROC) curve
- sample predictions
- optional misclassified or uncertain predictions

## Configuration

You can modify these values inside `train_cat_dog_from_raw_data_and_predict_viz_final.py`:

- `IMG_SIZE`
- `BATCH_SIZE`
- `SEED`
- `EPOCHS`
- `NEW_IMAGE_PATH`
- `CAT_FOLDERS`
- `DOG_FOLDERS`
- `SHOW_MISCLASSIFIED_POPUPS`
- `SHOW_UNCERTAIN_POPUPS`

## Notes

- The current script is designed for local execution with folder-based raw image data.
- The best model is saved based on validation accuracy.
- A pretrained ImageNet backbone is used through MobileNetV2.
- For reproducibility, a fixed random seed is used in dataset shuffling.
- Large datasets may require longer training time and more GPU or CPU memory.

## License

This project is licensed under the Apache License 2.0. See the `LICENSE` file for details.
All images and visual materials in this repository are protected by copyright. Unauthorized use, reproduction, or distribution is prohibited.

