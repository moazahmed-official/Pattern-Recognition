"""Five-fold evaluation using only the training split."""
import csv
import json
import platform
from pathlib import Path

import numpy as np
import scipy
import sklearn
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

ROOT = Path(__file__).resolve().parents[1]
X_FILE = '02_Feature_Extraction/X_train_hog.npy'
Y_FILE = '01_Data_Preparation/splits/y_train.npy'


def estimators():
    return {
        'KNN': Pipeline([('scaler', StandardScaler()), ('classifier', KNeighborsClassifier(n_neighbors=15))]),
        'Linear SVM': Pipeline([('scaler', StandardScaler()), ('classifier', LinearSVC(C=0.1, max_iter=5000, random_state=42))]),
        'Random Forest': RandomForestClassifier(n_estimators=400, n_jobs=-1, random_state=42),
        'RBF SVM': Pipeline([('scaler', StandardScaler()), ('classifier', SVC(C=10.0))]),
    }


def folds(X, y):
    return list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(X, y))


def evaluate(X, y, models=None):
    models = estimators() if models is None else models
    splits = folds(X, y)
    results = {}
    for name, model in models.items():
        scores = []
        for train, validation in splits:
            fitted = clone(model).fit(X[train], y[train])
            prediction = fitted.predict(X[validation])
            scores.append({'accuracy': float(accuracy_score(y[validation], prediction)),
                           'macro_f1': float(f1_score(y[validation], prediction, average='macro'))})
        results[name] = {'folds': scores}
        for metric in ('accuracy', 'macro_f1'):
            values = [score[metric] for score in scores]
            results[name][metric + '_mean'] = float(np.mean(values))
            results[name][metric + '_std'] = float(np.std(values, ddof=0))
    return results


def load_data():
    return np.load(ROOT / X_FILE), np.load(ROOT / Y_FILE)


def main():
    X, y = load_data()
    models = estimators()
    results = evaluate(X, y, models)
    params = {name: {k: v for k, v in model.get_params().items()
                     if k not in ('steps', 'scaler', 'classifier')}
              for name, model in models.items()}
    output = {'data_files': [X_FILE, Y_FILE], 'rows': len(y),
              'fold_settings': {'n_splits': 5, 'shuffle': True, 'random_state': 42, 'std_ddof': 0},
              'hyperparameters': params,
              'library_versions': {'python': platform.python_version(), 'numpy': np.__version__,
                                   'scipy': scipy.__version__, 'scikit_learn': sklearn.__version__},
              'results': results}
    directory = ROOT / '05_Reports_and_Results'
    with (directory / 'cross_validation_results.json').open('w') as f:
        json.dump(output, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n')
    with (directory / 'cross_validation_results.csv').open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['algorithm', 'fold', 'accuracy', 'macro_f1'])
        for name, result in results.items():
            for i, score in enumerate(result['folds'], 1):
                writer.writerow([name, i, score['accuracy'], score['macro_f1']])
            for stat in ('mean', 'std'):
                writer.writerow([name, stat, result['accuracy_' + stat], result['macro_f1_' + stat]])


if __name__ == '__main__':
    main()
