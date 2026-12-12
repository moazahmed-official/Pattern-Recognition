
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

The validation figure comes from the configuration fitted on 11,200 images; the test figure from the model refitted on 13,600. The test split was reused during development.

### 1.2 Test Set Metrics

| Metric | Score |
|---|---:|
| Accuracy | 87.00% |
| Weighted Precision | 87.27% |
| Weighted Recall | 87.00% |
| Weighted F1-score | 87.11% |
| Macro F1-score | 87.11% |

All four saved classifiers on the test split (HOG features, macro-averaged precision, recall and F1):

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| KNN | 0.8146 | 0.8248 | 0.8146 | 0.8145 |
| Linear SVM | 0.8492 | 0.8469 | 0.8492 | 0.8471 |
| Random Forest | 0.8237 | 0.8216 | 0.8237 | 0.8217 |
| RBF SVM | 0.8700 | 0.8727 | 0.8700 | 0.8711 |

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

### 1.4 Cross-validation (training split only)

Stratified 5-fold, mean ± population standard deviation. These are temporary fold models, not the saved models' test performance.

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| KNN | 0.8111 ± 0.0044 | 0.8105 ± 0.0043 |
| Linear SVM | 0.8294 ± 0.0068 | 0.8269 ± 0.0067 |
| Random Forest | 0.8205 ± 0.0110 | 0.8178 ± 0.0110 |
| RBF SVM | 0.8671 ± 0.0051 | 0.8673 ± 0.0048 |

### 1.5 Calibrated RBF SVM (test split, reused earlier)

Accuracy 0.8712 (original 0.8700), macro F1 0.8713, log loss 0.6466, multiclass Brier 0.2473, top-label ECE 0.0816, same class as the original on 98.67% of images. Calibration is imperfect: the model is under-confident between 0.7 and 0.8 and over-confident above 0.9. KNN and Random Forest probabilities were not assessed for calibration.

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

## 4. Multi-Object Detection (synthetic benchmark)

400 generated scenes per set from test-split drawings, seed 42, boxes matched at IoU 0.5. These are not hand-drawn pages.

| Set | Box precision | Box recall | Class-aware F1 | Exact object count | Exact per-class counts |
|---|---:|---:|---:|---:|---:|
| Clean (well separated) | 96.2% | 98.8% | 84.6% | 91.8% | 55.5% |
| Close (small gaps) | 95.8% | 97.9% | 83.9% | 87.5% | 50.0% |
| Overlap | 86.5% | 71.4% | 61.9% | 28.5% | 15.0% |

Even on clean scenes, only about half of the pages have every class count right, mainly because of classification errors.

Reproduce with `python 08_Detection/evaluate.py --source test --set clean --output /tmp/clean` (also `close`, `overlap`).

These figures were measured before the later preprocessing and detection fixes and were not recomputed. A 100-scene development re-check (exact total count, before → after) gave clean 89 → 90, close 83 → 82 and overlap 21 → 21, so no material change.

## 5. Hand-Drawn Pages

Not evaluated independently: no independently drawn pages have been supplied. See [REAL_SKETCH_EVALUATION.md](REAL_SKETCH_EVALUATION.md).

**Targeted image check (development-time, not independent).** The original models are unchanged; preprocessing and detection were fixed after poor results on 17 supplied internet images. Single-image correct predictions: 7/16 before, 9/16 after (dogs 3/11 → 5/11). One-drawing images counted as one object: 7/15 → 13/15. One composed two-drawing page with simulated uneven lighting and a table edge: 4 objects → 2. The same images guided the fixes. Keep these figures separate from the benchmark above. Unresolved: cat/dog confusion, detailed or shaded dog sketches, touching and overlapping drawings, unsupported objects, some background false detections.

## 6. Implementation Status

Implemented: dataset preparation, feature extraction, classification, K-Means clustering, saved-model inference, multi-object detection with bounding boxes, cross-validation, probability calibration, live cluster assignment and the Streamlit dashboard.

Not done: independent validation on real photos or scans, an "unknown" class, retraining on real-style data, deployment and authentication.
