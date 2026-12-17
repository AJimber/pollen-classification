# Pollen Classification

Pollen grain image classification using classical computer vision and machine learning techniques implemented in C++ with OpenCV.

## Overview

The project aims to classify pollen grains belonging to 15 different species from the BAA500 dataset using feature extraction, dimensionality reduction and supervised learning.

The final approach combines texture, gradient and morphological descriptors with a Support Vector Machine (SVM) and Test-Time Augmentation (TTA).

## Features

- Image histogram.
- Local Binary Patterns (LBP).
- Histogram of Oriented Gradients (HOG).
- Spatial histograms.
- Gabor filters.
- Bag of Visual Words (BoVW).
- Fisher Vectors.
- Principal Component Analysis (PCA).
- Pollen segmentation and morphological descriptors.
- Feature fusion and normalization.
- Rotation-based Test-Time Augmentation.

## Classifiers

- K-Nearest Neighbors (KNN).
- Support Vector Machines (SVM).
- Random Trees (RTrees).

## Dataset

The BAA500 dataset contains 30,000 grayscale pollen images with a resolution of 128 × 128 pixels.

| Split | Images |
|---|---:|
| Training | 24,000 |
| Validation | 3,000 |
| Test | 3,000 |

The dataset is not included in this repository.

## Results

| Method | Validation Accuracy |
|---|---:|
| Image Histogram + KNN | 33.73% |
| LBP + KNN | 43.47% |
| HOG + SVM | 73.03% |
| Fisher Vectors + SVM | 74.27% |
| HOG + LBP | 75.20% |
| HOG + LBP + Gabor | 77.50% |
| Fisher Feature Fusion | 80.57% |
| Morphological Feature Fusion | 84.20% |
| Extended Feature Fusion | 85.60% |
| Extended Feature Fusion + TTA | **86.47%** |

The final approach achieved a public Kaggle score of **84.33%**.

## Final Model

The final model combines 8,287 features extracted from the original and normalized pollen images.

- Classifier: SVM with RBF kernel.
- C: 5.
- Gamma: 1.
- TTA rotations: 0°, 90°, 180° and 270°.
- Validation accuracy: 86.47%.
- Model size: approximately 3.96 GiB.

The extended inference pipeline is implemented entirely in C++ using OpenCV.

## Requirements

- C++17.
- CMake.
- OpenCV 4.x.
- GCC or Clang.

## Build

```bash
cmake -S . -B build
cmake --build build -j4
```

## Usage

Display the available training and inference options:

```bash
./build/train_clf --help
./build/test_clf --help
```

Evaluate a trained model:

```bash
./build/test_clf data/train valid model.pollen predictions.csv
```

The extended model uses a custom `.pollen` container to store the trained classifier, feature extractors and fusion parameters.

Datasets and trained models must be provided separately.

## Compatibility

| Platform | Architecture | OpenCV |
|---|---|---|
| macOS | ARM64 | 4.14.0 |
| Debian Linux | x86-64 | 4.10.0 |

The original project passed all 13 official unit tests on both platforms. The university-provided test binaries are not included in this repository.

Full extended model inference was validated on macOS.

## Limitations

- High memory and storage requirements for the final model.
- Computational overhead from feature extraction and TTA.
- Potential overfitting.
- Full extended model inference has not been validated on Linux.
- The complete experimental training and model packaging pipeline is not included.

## Acknowledgments

This project is based on the original teaching framework provided by FJMC at the University of Córdoba (UCO).

Original copyright notices are retained in the corresponding source files.

## License

The MIT license applies only to original contributions to this project. Third-party code remains subject to its respective copyright and licensing terms.