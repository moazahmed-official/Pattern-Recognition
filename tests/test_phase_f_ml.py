import csv
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '03_Classification'))
import cross_validation as cv
from calibrate_rbf_svm import metrics
from shape_features import extract_shape_features


class PhaseFTests(unittest.TestCase):
    def test_shapes(self):
        for split in ('train', 'val', 'test'):
            X = np.load(ROOT / f'01_Data_Preparation/splits/X_{split}.npy')
            expected = np.load(ROOT / f'02_Feature_Extraction/X_{split}_shape.npy')
            np.testing.assert_array_equal(np.array([extract_shape_features(x) for x in X]), expected)

    def test_cv_data_and_folds(self):
        with patch.object(cv.np, 'load', side_effect=[np.zeros((10, 2)), np.arange(10)]) as load:
            cv.load_data()
        self.assertEqual([str(c.args[0].relative_to(ROOT)) for c in load.call_args_list], [cv.X_FILE, cv.Y_FILE])
        X = np.arange(200).reshape(100, 2)
        y = np.tile(np.arange(2), 50)
        first = cv.folds(X, y)
        for (a, b), (c, d) in zip(first, cv.folds(X, y)):
            np.testing.assert_array_equal(a, c)
            np.testing.assert_array_equal(b, d)
        model = Pipeline([('scaler', StandardScaler()), ('classifier', DummyClassifier())])
        sizes = []
        fit = StandardScaler.fit
        def spy(scaler, values, *args, **kwargs):
            sizes.append(len(values))
            return fit(scaler, values, *args, **kwargs)
        with patch.object(StandardScaler, 'fit', spy):
            result = cv.evaluate(X, y, {'dummy': model})
            self.assertEqual(result, cv.evaluate(X, y, {'dummy': model}))
        self.assertEqual(sizes, [80] * 10)

    def test_model_parameters(self):
        names = {'KNN': 'knn', 'Linear SVM': 'linear_svm', 'Random Forest': 'random_forest', 'RBF SVM': 'rbf_svm'}
        for name, model in cv.estimators().items():
            path = ROOT / f'03_Classification/{names[name]}_model.joblib'
            if name == 'Random Forest' and not path.exists():
                continue
            saved = joblib.load(path)['model']
            self.assertEqual(type(model), type(saved))
            a, b = model.get_params(), saved.get_params()
            self.assertEqual(a.keys(), b.keys())
            for key in a:
                if key == 'steps':
                    self.assertEqual([(n, type(v)) for n, v in a[key]], [(n, type(v)) for n, v in b[key]])
                elif key in ('scaler', 'classifier'):
                    self.assertEqual(type(a[key]), type(b[key]))
                else:
                    self.assertEqual(a[key], b[key], key)

    def test_cv_report(self):
        report = json.loads((ROOT / '05_Reports_and_Results/cross_validation_results.json').read_text())
        with (ROOT / '05_Reports_and_Results/cross_validation_results.csv').open() as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            result = report['results'][row['algorithm']]
            for metric in ('accuracy', 'macro_f1'):
                value = result[metric + '_' + row['fold']] if row['fold'] in ('mean', 'std') else result['folds'][int(row['fold']) - 1][metric]
                self.assertEqual(float(row[metric]), value)
        self.assertEqual(len(rows), len(report['results']) * 7)

    def test_calibration(self):
        model = joblib.load(ROOT / '03_Classification/calibrated_rbf_svm_model.joblib')['model']
        X = np.load(ROOT / '02_Feature_Extraction/X_test_hog.npy')
        y = np.load(ROOT / '01_Data_Preparation/splits/y_test.npy')
        original = joblib.load(ROOT / '03_Classification/best_pattern_recognition_model.joblib')['model'].predict(X)
        probabilities = model.predict_proba(X)
        np.testing.assert_allclose(probabilities.sum(axis=1), 1)
        np.testing.assert_array_equal(model.predict(X), model.classes_[probabilities.argmax(axis=1)])
        actual = metrics(model, X, y, original)
        saved = json.loads((ROOT / '05_Reports_and_Results/calibration_results.json').read_text())
        self.assertEqual(actual, saved)


if __name__ == '__main__':
    unittest.main()
