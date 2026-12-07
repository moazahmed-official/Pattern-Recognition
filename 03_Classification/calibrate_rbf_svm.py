"""Calibrate the selected RBF SVM on train and validation only."""
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, f1_score, log_loss, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold

from cross_validation import estimators

ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = ['cat', 'dog', 'car', 'tree', 'house', 'bicycle', 'airplane', 'fish']


def metrics(model, X, y, original):
    probabilities = model.predict_proba(X)
    predicted = model.classes_[probabilities.argmax(axis=1)]
    confidence = probabilities.max(axis=1)
    correct = predicted == y
    bins = []
    indices = np.minimum((confidence * 10).astype(int), 9)
    for i in range(10):
        mask = indices == i
        bins.append({'lower': i / 10, 'upper': (i + 1) / 10, 'count': int(mask.sum()),
                     'mean_confidence': float(confidence[mask].mean()) if mask.any() else None,
                     'accuracy': float(correct[mask].mean()) if mask.any() else None})
    ece = sum(b['count'] / len(y) * abs(b['mean_confidence'] - b['accuracy'])
              for b in bins if b['count'])
    return {'accuracy': float(accuracy_score(y, predicted)),
            'macro_precision': float(precision_score(y, predicted, average='macro')),
            'macro_recall': float(recall_score(y, predicted, average='macro')),
            'macro_f1': float(f1_score(y, predicted, average='macro')),
            'log_loss': float(log_loss(y, probabilities, labels=model.classes_)),
            'multiclass_brier_score': float(np.mean(np.sum((probabilities - (y[:, None] == model.classes_)) ** 2, axis=1))),
            'multiclass_brier_definition': 'Mean over rows of the sum over classes of (predicted probability - one-hot outcome)^2.',
            'top_label_ece': float(ece), 'ece_bins': bins,
            'ece_definition': '10 equal-width confidence bins [lower, upper), with 1 included in the last bin; weighted mean absolute confidence-accuracy gap.',
            'agreement_with_original': float(np.mean(predicted == original)),
            'original_accuracy': float(accuracy_score(y, original)),
            'note': 'The test split had already been reused during the project, so figures are indicative.'}


def main():
    features = ROOT / '02_Feature_Extraction'
    splits = ROOT / '01_Data_Preparation/splits'
    X = np.concatenate([np.load(features / f'X_{s}_hog.npy') for s in ('train', 'val')])
    y = np.concatenate([np.load(splits / f'y_{s}.npy') for s in ('train', 'val')])
    model = CalibratedClassifierCV(estimator=estimators()['RBF SVM'], method='sigmoid',
                                   cv=StratifiedKFold(5, shuffle=True, random_state=42), ensemble=False)
    model.fit(X, y)
    X_test = np.load(features / 'X_test_hog.npy')
    y_test = np.load(splits / 'y_test.npy')
    original = joblib.load(ROOT / '03_Classification/best_pattern_recognition_model.joblib')['model'].predict(X_test)
    result = metrics(model, X_test, y_test, original)
    prediction = model.classes_[model.predict_proba(X_test).argmax(axis=1)]
    artifact = {'model': model, 'algorithm': 'Calibrated RBF SVM', 'feature_type': 'HOG',
                'class_names': CLASS_NAMES, 'test_accuracy': result['accuracy'],
                'test_weighted_f1': float(f1_score(y_test, prediction, average='weighted')),
                'test_macro_f1': result['macro_f1'],
                'best_parameters': {'C': 10.0, 'gamma': 'scale', 'kernel': 'rbf'}}
    joblib.dump(artifact, ROOT / '03_Classification/calibrated_rbf_svm_model.joblib', compress=3)
    with (ROOT / '05_Reports_and_Results/calibration_results.json').open('w') as f:
        json.dump(result, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
