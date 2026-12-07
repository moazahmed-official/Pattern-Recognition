
# Results and Evaluation

## 1. Classification Results

Four classification algorithms were evaluated using three feature representations:

- K-Nearest Neighbors (KNN)
- Linear Support Vector Machine (LinearSVC)
- Random Forest
- RBF Support Vector Machine (RBF SVM)

Feature representations:
- Pixel
- HOG
- Shape

### 1.1 Best Model

The best-performing configuration was:

| Parameter | Value |
|---|---|
| Algorithm | RBF SVM |
| Feature Representation | HOG |
| C | 10 |
| Gamma | scale |
| Validation Accuracy | 87.875% |
| Test Accuracy | 87.00% |

### 1.2 Test Set Metrics

| Metric | Score |
|---|---:|
| Accuracy | 87.00% |
| Weighted Precision | 87.27% |
| Weighted Recall | 87.00% |
| Weighted F1-score | 87.11% |
| Macro F1-score | 87.11% |

### 1.3 Class-wise F1-score

| Class | F1-score |
|---|---:|
| Cat | 0.81 |
| Dog | 0.70 |
| Car | 0.90 |
| Tree | 0.94 |
| House | 0.96 |
| Bicycle | 0.91 |
| Airplane | 0.85 |
| Fish | 0.90 |

The House and Tree classes achieved the strongest F1-scores.

Dog was the most challenging class, with an F1-score of 0.70. This indicates that distinguishing visually similar dog drawings remains an area for improvement.

## 2. K-Means Clustering Results

K-Means was evaluated using Pixel, HOG, and Shape features.

The best K value for each representation was selected using the validation Silhouette Score.

### 2.1 Test Set Results

| Feature | Best K | Silhouette Score | Davies-Bouldin Index | ARI |
|---|---:|---:|---:|---:|
| Pixel | 4 | 0.056451 | 4.706727 | 0.175216 |
| HOG | 4 | 0.106204 | 3.465346 | 0.191052 |
| Shape | 12 | 0.132026 | 1.761044 | 0.083579 |

### 2.2 Interpretation

- Shape features achieved the highest Silhouette Score and the lowest Davies-Bouldin Index, indicating better internal cluster separation.
- HOG achieved the highest Adjusted Rand Index (ARI), indicating the strongest agreement between cluster assignments and the reference class labels among the three feature representations.
- Pixel features achieved lower clustering scores compared with HOG and Shape in these experiments.

ARI is a clustering agreement metric. It should not be interpreted as classification accuracy.

## 3. Overall Findings

### Classification

RBF SVM with HOG features achieved 87% test accuracy and was selected as the best classification configuration.

### Clustering

The best clustering representation depends on the evaluation metric:
- Shape performed best in internal cluster separation.
- HOG performed best in agreement with the reference labels according to ARI.

## 4. Current Implementation Status

Implemented:
- Dataset preparation
- Feature extraction
- Classification experiments
- Classification evaluation
- K-Means clustering
- Clustering evaluation
- Model saving and inference scripts
- Documentation of the implemented components

Not yet implemented in this handoff:
- Multi-object detection and bounding-box prediction
- Interactive dashboard

These components are planned as subsequent development stages.
