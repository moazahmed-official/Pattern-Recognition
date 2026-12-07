import io
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '09_Dashboard'))
import data_access as data
from ui import friendly_error
import clustering_page
import ui

class DashboardTests(unittest.TestCase):
    def test_pages(self):
        app = AppTest.from_file(str(ROOT / '09_Dashboard/app.py'), default_timeout=180).run()
        self.assertFalse(app.exception)
        for page in ('Image Prediction', 'Model Comparison', 'K-Means Clustering'):
            app.switch_page({'Image Prediction':'prediction_page.py', 'Model Comparison':'comparison_page.py', 'K-Means Clustering':'clustering_page.py'}[page]).run(timeout=180)
            self.assertFalse(app.exception)

    def test_prediction(self):
        content = (ROOT / '06_Samples/test_sample.png').read_bytes()
        actual, _ = data.predict(content, 'Single')
        expected = data.inference.predict_image(io.BytesIO(content))
        self.assertEqual(actual, expected)
        self.assertEqual(actual['top3'], expected['top3'])
        actual, _ = data.predict(content, 'Multi-object')
        self.assertEqual(actual, data.detector.detect(io.BytesIO(content)))

    def test_invalid_and_blank(self):
        with self.assertRaises(data.InvalidImageError):
            data.predict(b'bad image', 'Single')
        out = io.BytesIO()
        Image.new('RGB', (30, 30), 'white').save(out, format='PNG')
        self.assertEqual(data.predict(out.getvalue(), 'Single')[0]['status'], 'no_object')
        out = io.BytesIO()
        Image.new('1', (5001, 5000)).save(out, format='PNG')
        with self.assertRaisesRegex(data.InvalidImageError, '25 megapixel'):
            data.predict(out.getvalue(), 'Single')

    def test_friendly_errors_and_palette(self):
        for exc in (FileNotFoundError(2, 'missing', str(ROOT / 'missing.npy')),
                    data.InvalidImageError('bad <_io.BytesIO object at 0x123>')):
            message = ui.friendly_error(exc)
            self.assertNotIn(str(ROOT), message)
            self.assertNotIn('BytesIO', message)
        scale = clustering_page.cluster_scale(12).to_dict()
        self.assertEqual(scale['domain'], list(range(12)))
        self.assertEqual(len(set(scale['range'])), 12)
        self.assertEqual(data.saved_report('Random Forest'), (0.8237, 0.8217))

    def test_unsupported_colour_mode_message(self):
        out = io.BytesIO()
        Image.new('CMYK', (30, 30)).save(out, format='JPEG')
        with self.assertRaises(data.InvalidImageError) as caught:
            data.predict(out.getvalue(), 'Single')
        self.assertIn('colour mode', friendly_error(caught.exception))

    def test_comparison_and_cache(self):
        data._comparison.clear()
        with patch.object(data.joblib, 'load', wraps=data.joblib.load) as load:
            for name in ('KNN', 'Linear SVM', 'RBF SVM'):
                result = data.comparison(name)
                self.assertAlmostEqual(result['accuracy'], result['saved_accuracy'])
                self.assertAlmostEqual(result['weighted_f1'], result['saved_weighted_f1'])
                data.comparison(name)
            self.assertEqual(load.call_count, 3)
        # Simulate a fresh clone: the Random Forest file is not tracked by Git.
        with patch.dict(data.MODELS, {'Random Forest': 'absent'}):
            with self.assertRaises(FileNotFoundError):
                data.comparison('Random Forest')
            app = AppTest.from_file(str(ROOT / '09_Dashboard/app.py'), default_timeout=180).run()
            app.switch_page('comparison_page.py').run()
            self.assertFalse(app.exception)
            self.assertIn('Random Forest unavailable', app.warning[0].value)
            self.assertEqual(list(app.dataframe[0].value['Model']),
                             ['KNN', 'Linear SVM', 'RBF SVM'])
        with patch.object(data, 'BASE_DIR', ROOT / 'missing'):
            with self.assertRaises(FileNotFoundError):
                data.comparison('KNN')

    def test_pca_and_saved_labels(self):
        result = data.clusters('Shape', 'test')
        np.testing.assert_allclose(result['pca_mean'], result['train_mean'], atol=1e-6)
        self.assertFalse(np.allclose(result['pca_mean'], result['plot_mean']))
        model = data.joblib.load(ROOT / '04_KMeans/Shape_kmeans.pkl')
        scaler = data.joblib.load(ROOT / '04_KMeans/Shape_scaler.pkl')
        train = scaler.transform(np.load(ROOT / '02_Feature_Extraction/X_train_shape.npy'))
        np.testing.assert_array_equal(model.predict(train.astype(model.cluster_centers_.dtype)), model.labels_)

if __name__ == '__main__':
    unittest.main()
