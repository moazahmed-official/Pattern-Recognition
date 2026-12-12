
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

Candidate configurations were fitted on the 11,200 training samples and compared on validation. The four saved classifiers were then refitted on training + validation (13,600 samples) and evaluated on test. K-Means, its scalers and the dashboard's PCA use the 11,200 training samples only.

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

### 4.1 Cross-validation

Stratified 5-fold (shuffled, seed 42) on the 11,200 training samples only, HOG features, with the already selected settings. Scaling is inside each fold's pipeline. Validation and test files are not read. It was run after model selection and did not choose any setting. Script: `03_Classification/cross_validation.py`.

### 4.2 Probabilities

A separate model, `calibrated_rbf_svm_model.joblib`, applies sigmoid calibration (`CalibratedClassifierCV`, 5 stratified folds, `ensemble=False`) to the same RBF SVM settings on the 13,600 training and validation samples. Its class is the largest of its own probabilities. The original model is unchanged and is still the default. Script: `03_Classification/calibrate_rbf_svm.py`.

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

No test samples were used to fit any model. However, the test split was looked at repeatedly during later development (model comparison, inference checks and detection benchmarks), so test results are indicative rather than a single untouched final evaluation.

## 7. Implementation Notes

The project includes separate implementation and inference files for classification and K-Means.

The classification inference pipeline extracts HOG features from an input image before passing them to the saved classification model.

The K-Means inference pipeline loads the corresponding scaler and clustering model, transforms the input features, and predicts cluster assignments.

Uploaded images are prepared by `03_Classification/preprocessing.py` (ink mask, crop, centred 28×28 image) before HOG extraction. Before the ink mask is made, solid dark bands along the page edge (letterbox bars, table edges) are blanked so they do not define the background; a picture is inverted only when its marks are lighter than its background (a dim photo of paper is not inverted); and on a strongly coloured picture only the dark outlines are kept as ink, not the coloured fill. Training used the 28×28 dataset images, so uploads can differ from the training data. The saved models, feature dimensions and class mapping are unchanged.

The SVM classifiers return one decision value per class. These rank the classes; they are not probabilities.

For cluster assignment of an upload, the same preparation is followed by Pixel, HOG or Shape extraction (`shape_features.py`, copied from the preparation notebook and checked against the saved arrays), the saved scaler and the saved K-Means model.

## 8. Multi-Object Detection

Detection is classical image processing, not a trained detector: foreground ink is extracted, page-edge lines are removed, captions, watermarks and small marks that lie away from every large drawing are dropped (multi-object only; Single mode keeps all marks), nearby connected strokes are grouped, a group is split again when it holds comparably sized separate clusters, and each group is classified by the same HOG + RBF SVM model.

It is benchmarked on synthetic scenes composed from dataset drawings (400 scenes per set, seed 42). Hand-drawn pages are evaluated separately; see [REAL_SKETCH_EVALUATION.md](REAL_SKETCH_EVALUATION.md), which also records a small targeted check on 17 supplied images (used while developing the preprocessing and detection fixes, so not independent).
