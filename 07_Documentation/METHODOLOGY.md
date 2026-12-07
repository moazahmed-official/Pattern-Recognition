
# Methodology

## 1. Dataset

The project uses the Google Quick, Draw! dataset.

Eight drawing classes were selected:
- Cat
- Dog
- Car
- Tree
- House
- Bicycle
- Airplane
- Fish

The dataset contains 16,000 samples:
- 2,000 samples per class.
- Each drawing is represented as a 28 × 28 grayscale image.

## 2. Data Preparation

The selected drawings were converted into image arrays and organized into:
- X: image data.
- y: corresponding class labels.
- class_names: class names.

The dataset was divided using stratified splitting to preserve class distribution:

| Split | Samples |
|---|---:|
| Training | 11,200 |
| Validation | 2,400 |
| Testing | 2,400 |
| Total | 16,000 |

Each split contains samples from all eight classes.

## 3. Feature Extraction

Three feature representations were prepared.

### 3.1 Pixel Features

Each 28 × 28 image is represented as a flattened vector.

Feature dimension: 784.

### 3.2 HOG Features

Histogram of Oriented Gradients (HOG) represents local image gradients and edge directions.

Configuration:
- Orientations: 9
- Pixels per cell: (7, 7)
- Cells per block: (2, 2)
- Block normalization: L2-Hys

Feature dimension: 324.

### 3.3 Shape Features

Twelve shape-related features were extracted:
- Area
- Perimeter
- Aspect ratio
- Extent
- Solidity
- Seven transformed Hu moments

Feature dimension: 12.

## 4. Classification

The classification experiments compare four algorithms:

1. K-Nearest Neighbors (KNN)
2. Linear Support Vector Machine (LinearSVC)
3. Random Forest
4. Radial Basis Function Support Vector Machine (RBF SVM)

The experiments use the three feature representations:
- Pixel
- HOG
- Shape

Model configurations were evaluated to identify the best-performing combination.

The best selected model was:
- Algorithm: RBF SVM
- Feature representation: HOG
- C: 10
- Gamma: scale

The final model was evaluated on the held-out test set.

Evaluation metrics include:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- Class-wise performance

## 5. K-Means Clustering

K-Means was applied independently to the Pixel, HOG, and Shape feature representations.

### 5.1 Feature Scaling

StandardScaler was used to scale the features.

To avoid data leakage:
- The scaler was fitted using training data only.
- The fitted scaler was then applied to validation and test data.

### 5.2 Clustering Configuration

The following K values were evaluated:

K = [4, 6, 8, 10, 12]

Other configuration:
- Random state: 42
- Number of initializations (n_init): 10

K-Means was fitted on training features without using class labels.

### 5.3 Model Selection

The best K value for each feature representation was selected using the validation Silhouette Score.

### 5.4 Evaluation

The selected clustering configurations were evaluated on the test set using:

- Silhouette Score
- Davies-Bouldin Index
- Adjusted Rand Index (ARI)

Class labels were used only for evaluation metrics that require reference labels, such as ARI. They were not used to fit K-Means.

## 6. Data Leakage Prevention

The dataset was split before the model evaluation process.

For K-Means feature scaling, StandardScaler was fitted only on the training data. Validation and test data were transformed using the fitted scaler.

The test set was kept separate from the training and validation stages and used for final evaluation.

## 7. Implementation Notes

The project includes separate implementation and inference files for classification and K-Means.

The classification inference pipeline extracts HOG features from an input image before passing them to the saved classification model.

The K-Means inference pipeline loads the corresponding scaler and clustering model, transforms the input features, and predicts cluster assignments.

Image preprocessing details should follow the exact implementation used in the training notebooks.
