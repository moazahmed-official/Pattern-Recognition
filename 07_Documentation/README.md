# Smart Sketch Recognition and Multi-Object Detection System

## Project Overview

A Pattern Recognition project for classifying hand-drawn sketches
using traditional machine learning algorithms and exploring
unsupervised learning through K-Means clustering.

## Dataset

Source: Google Quick, Draw! Dataset

Total Images: 16,000

Number of Classes: 8

Classes:
- Cat
- Dog
- Car
- Tree
- House
- Bicycle
- Airplane
- Fish

Image Size: 28x28 Grayscale

## Data Preparation

- Training: 11,200 images (70%)
- Validation: 2,400 images (15%)
- Testing: 2,400 images (15%)

Stratified splitting was used.

## Feature Extraction

Three feature types were extracted:

1. Pixel Features: 784 dimensions.
2. HOG Features: 324 dimensions.
3. Shape Features: 12 dimensions.

## Classification

Algorithms evaluated:

- K-Nearest Neighbors (KNN)
- Linear SVM
- RBF SVM
- Random Forest

Best Model:
- Algorithm: RBF SVM
- Features: HOG
- C: 10
- Gamma: scale
- Validation Accuracy: 87.875%
- Test Accuracy: 87%

## K-Means Clustering

K-Means was applied to Pixel, HOG, and Shape features.

| Feature | Best K | Silhouette | Davies-Bouldin | ARI |
|---------|--------|------------|----------------|-----|
| Pixel | 4 | 0.056451 | 4.706727 | 0.175216 |
| HOG | 4 | 0.106204 | 3.465346 | 0.191052 |
| Shape | 12 | 0.132026 | 1.761044 | 0.083579 |

ARI is a clustering evaluation metric, not classification accuracy.

## Technologies

- Python
- NumPy
- Pandas
- Scikit-learn
- Scikit-image
- Matplotlib
- Pillow
- Joblib
- Google Colab

## Project Structure

- 01_Data_Preparation
- 02_Feature_Extraction
- 03_Classification
- 04_KMeans
- 05_Reports_and_Results
- 06_Samples
- 07_Documentation

## Implementation Status

Completed:
- Dataset preparation.
- Feature extraction.
- Classification experiments.
- K-Means experiments.
- Model saving and inference testing.
- Evaluation reports.

Not yet implemented:
- Multi-object detection and bounding-box annotations.
- Interactive dashboard.

## Important Notes

The best classification model achieved 87% test accuracy.

A separate inference test on 100 images achieved 84% accuracy.

K-Means is evaluated using clustering metrics rather than accuracy.

## Team

Add team members and supervisor information here.

## Setup and inference

Python 3.12 is validated. Python 3.14 fails to build the pinned scikit-image 0.25.2.
Create an environment and install the dependencies:

```sh
python3.12 -m venv .venv        # or, without a system 3.12: uv venv -p 3.12 --seed .venv
source .venv/bin/activate
pip install -r requirements.txt
python 03_Classification/inference.py path/to/sketch.png
python -m unittest discover -s tests -v
python tests/evaluate_inference.py --split val
```
