# Project Structure

## Main Directory

Smart_Sketch_Dashboard_Handoff/

### 01_Data_Preparation/
Contains the original dataset, processed images, labels,
class names, and train/validation/test splits.

- X.npy: All processed images.
- y.npy: Corresponding class labels.
- class_names.json: Class names.
- raw/: Original NDJSON dataset files.
- splits/: Training, validation, and testing data.

### 02_Feature_Extraction/
Contains extracted features for all data splits.

- Pixel: 784 features per image.
- HOG: 324 features per image.
- Shape: 12 features per image.

### 03_Classification/
Contains classification models and inference files.

- best_pattern_recognition_model.joblib: Selected model.
- knn_model.joblib: KNN model.
- linear_svm_model.joblib: Linear SVM model.
- rbf_svm_model.joblib: RBF SVM model.
- random_forest_model.joblib: Random Forest model.
- inference.py: Predicts the class of a new sketch.
- model_metadata.json: Selected model information.
- classification_notebook.ipynb: Classification experiments.

### 04_KMeans/
Contains clustering models, scalers, and inference scripts.

- Pixel_kmeans.pkl and Pixel_scaler.pkl.
- HOG_kmeans.pkl and HOG_scaler.pkl.
- Shape_kmeans.pkl and Shape_scaler.pkl.
- inference.py: Predicts cluster assignments.
- cluster_visualizations/: PCA cluster plots.
- all_kmeans_results.csv: Experiment results.
- final_feature_comparison.csv: Feature comparison.

### 05_Reports_and_Results/
Contains final evaluation reports and visualizations.

Classification:
- Classification results.
- Class performance report.
- Confusion matrix.
- Error analysis.
- Model metadata.

KMeans:
- Clustering experiment results.
- Feature comparison.
- PCA visualizations.

### 06_Samples/
Contains sample test images organized by class.

There are 5 sample images for each of the 8 classes.

### 07_Documentation/
Contains project documentation files.

- README.md
- PROJECT_STRUCTURE.md
- Additional technical documentation.

## Important

The classification inference script expects an image input.

The K-Means inference script expects an already extracted
feature array saved as a NumPy .npy file.

The two inference scripts have different input requirements.
