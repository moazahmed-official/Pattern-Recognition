import io
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '09_Dashboard'))
import batch
import history
import data_access as data
from preprocessing import prepare_image, hog_features, hog_visualization


def sketch():
    image = Image.new('L', (100, 100), 255)
    ImageDraw.Draw(image).line([(20, 20), (70, 70), (20, 70)], fill=0, width=5)
    out = io.BytesIO()
    image.save(out, format='PNG')
    return out.getvalue()


class DashboardC2(unittest.TestCase):
    def test_trace_and_hog(self):
        content = sketch()
        trace = {}
        prepared = prepare_image(io.BytesIO(content), trace)
        np.testing.assert_array_equal(prepared, prepare_image(io.BytesIO(content)))
        features, visual = hog_visualization(prepared)
        np.testing.assert_array_equal(features, hog_features(prepared))
        np.testing.assert_array_equal(features.reshape(1, -1), data.inference.extract_hog_features(io.BytesIO(content)))
        self.assertEqual(len(features), 324)
        self.assertEqual(visual.shape, (280, 280))
        self.assertGreater(visual.max(), 200)
        # A vertical edge (horizontal gradient) must be drawn as a vertical line.
        edge = np.full((28, 28), 255, np.uint8)
        edge[:, 10:] = 0
        drawing = hog_visualization(edge)[1]
        cell = drawing[75:135, 75:135] > 200
        self.assertGreater(np.ptp(np.nonzero(cell)[0]), 3 * np.ptp(np.nonzero(cell)[1]))
        trace = {}
        np.testing.assert_array_equal(prepare_image(prepared, trace), prepared)
        self.assertTrue(trace['unchanged'])

    def test_detection_crops_and_batch(self):
        content = sketch()
        crops = []
        result = data.detector.detect(io.BytesIO(content), crops)
        self.assertEqual(result, data.detector.detect(io.BytesIO(content)))
        for crop, obj in zip(crops, result['objects']):
            prediction = data.inference.predict_image(crop)
            self.assertEqual(prediction['predicted_class'], obj['class_name'])
            self.assertEqual(prediction['top3'], obj['top3'])
        rows, _, _ = batch.run([('a.png', content), ('bad.png', b'bad'), ('a.png', content)], 'Single')
        self.assertEqual(list(rows.Status), ['ok', 'error', 'ok'])
        self.assertEqual(rows.iloc[0]['Predicted class'], data.inference.predict_image(io.BytesIO(content))['predicted_class'])
        images, objects, _ = batch.run([('a.png', content)], 'Multi-object')
        self.assertEqual(images.iloc[0]['Total objects'], len(objects))
        with self.assertRaises(ValueError): batch.validate_batch([('a', b'')] * 51, 'Single')
        with self.assertRaises(ValueError): batch.validate_batch([('a', b'')] * 21, 'Multi-object')
        oversized = b'x' * (10 * 1024 * 1024 + 1)
        rows, _, _ = batch.run([('a.png', content), ('large.png', oversized), ('b.png', content)], 'Single')
        self.assertEqual(list(rows.Status), ['ok', 'error', 'ok'])
        self.assertIn('10 MB', rows.iloc[1]['Message'])
        batch.validate_batch([('large.png', oversized)], 'Single')
        with self.assertRaises(ValueError): batch.validate_batch([('a', oversized)] * 10, 'Single')
        images, _, _ = batch.run([('a.png', content), ('bad.png', b'bad')], 'Multi-object')
        csv = history.csv_bytes(images).decode()
        self.assertNotIn('1.0', csv)
        self.assertEqual(str(images['Total objects'].dtype), 'Int64')

    def test_pages_and_session_isolation(self):
        from streamlit.testing.v1 import AppTest
        for page in ('feature_page.py', 'batch_page.py', 'history_page.py'):
            app = AppTest.from_file(str(ROOT / '09_Dashboard' / page)).run()
            self.assertFalse(app.exception, page)
        first = AppTest.from_file(str(ROOT / '09_Dashboard' / 'history_page.py')).run()
        second = AppTest.from_file(str(ROOT / '09_Dashboard' / 'history_page.py')).run()
        first.session_state['history_entries'] = [{'Filename': 'private'}]
        with self.assertRaises(KeyError): second.session_state['history_entries']

    def test_history_and_csv(self):
        state = {}
        for i in range(205):
            history.add(state, '=name', 'Single', {'status': 'ok', 'predicted_class': 'cat'}, key=i)
        history.add(state, 'duplicate', 'Single', key=204)
        self.assertEqual(len(state['history_entries']), 200)
        frame = history.filtered(state, 'cat', 'Single', 'ok')
        self.assertEqual(len(frame), 200)
        import pandas as pd
        restored = pd.read_csv(io.BytesIO(history.csv_bytes(frame)))
        self.assertEqual(restored.iloc[0]['Filename'], "'=name")
        self.assertEqual(restored.iloc[0]['Prediction'], 'cat')
        for i in range(205, 705):
            history.add(state, 'name', 'Multi-object', {'status': 'ok', 'count': 4}, key=i)
        self.assertEqual(len(state['history_seen']), 500)
        self.assertNotIn(0, state['history_seen'])
        history.add(state, 'error', 'Multi-object', status='error', key=705)
        exported = history.csv_bytes(history.filtered(state)).decode()
        self.assertIn(',4,ok', exported)
        self.assertNotIn(',4.0,ok', exported)
        history.clear(state)
        history.add(state, 'duplicate', 'Single', key=705)
        self.assertTrue(history.filtered(state).empty)


if __name__ == '__main__': unittest.main()
