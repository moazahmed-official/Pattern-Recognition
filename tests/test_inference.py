import ast
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '03_Classification'))
sys.path.insert(0, str(ROOT / 'tests'))
from preprocessing import InvalidImageError, prepare_image, hog_features
from inference import predict_image, load_model, extract_hog_features
from evaluate_inference import drawings, render, split_data


class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x = np.load(ROOT / '01_Data_Preparation/X.npy')

    def test_prepared_all_and_features(self):
        for image in self.x:
            np.testing.assert_array_equal(prepare_image(image), image)
        for split in ('train', 'val', 'test'):
            images = np.load(ROOT / f'01_Data_Preparation/splits/X_{split}.npy')
            expected = np.load(ROOT / f'02_Feature_Extraction/X_{split}_hog.npy')
            for image, feature in zip(images, expected):
                np.testing.assert_array_equal(hog_features(image), feature)

    def test_variants(self):
        for size, box, width in [((256,256),(40,50,190,180),3), ((512,300),(10,10,180,130),8), ((1024,700),(500,300,800,500),1)]:
            image = Image.new('L', size, 255)
            ImageDraw.Draw(image).rectangle(box, outline=0, width=width)
            for variant in (image, ImageOps.invert(image), ImageOps.colorize(image, '#222222', '#dddddd')):
                out = prepare_image(variant)
                self.assertEqual(out.shape, (28,28))
                self.assertLess(out.min(), 255)
                self.assertEqual(extract_hog_features(variant).shape, (1,324))
        for color in ((0,0,0,255), (255,255,255,255)):
            image = Image.new('RGBA', (256,256))
            ImageDraw.Draw(image).line((40,40,200,200), fill=color, width=3)
            stream = io.BytesIO(); image.save(stream, format='PNG'); stream.seek(0)
            self.assertIsNotNone(prepare_image(stream))

    def test_equivalent_drawings_prepare_identically(self):
        raw = drawings()
        for idx in split_data('val')[2][:40]:
            base = prepare_image(render(raw[idx]))
            white_on_clear = np.zeros((256, 256, 4), np.uint8)
            white_on_clear[..., :3] = 255
            white_on_clear[..., 3] = 255 - np.asarray(render(raw[idx]))
            for variant in (render(raw[idx], transparent=True), render(raw[idx], inverted=True),
                            white_on_clear, render(raw[idx]).convert('RGB')):
                np.testing.assert_array_equal(prepare_image(variant), base)
            # Position and canvas size must not matter (no stroke clipped at an edge).
            np.testing.assert_array_equal(
                prepare_image(render(raw[idx], size=1024, offset=(500, 300))),
                prepare_image(render(raw[idx], size=700, offset=(9, 400))))

    def test_prepared_sketch_in_other_modes_and_polarity(self):
        for image in self.x[::400]:
            clear = np.zeros((28, 28, 4), np.uint8)
            clear[..., 3] = 255 - image
            for variant in (255 - image, np.dstack([image] * 3), clear):
                np.testing.assert_array_equal(prepare_image(variant), image)

    def test_accuracy_on_validation_subset(self):
        # Regression floor on 160 validation drawings (the model saw these in training,
        # so this checks preprocessing only, not generalisation).
        raw = drawings()
        _, y, indices = split_data('val')
        subset = indices[:160]
        model = load_model()['model']
        for options in ({}, {'size': 512, 'scale': .5, 'offset': (10, 10)},
                        {'width': 8}, {'width': 1}):
            features = np.vstack([extract_hog_features(render(raw[i], **options)) for i in subset])
            self.assertGreaterEqual(np.mean(model.predict(features) == y[subset]), .85, options)

    def test_blank_and_errors(self):
        noise = np.random.default_rng(0).integers(247, 256, (200, 300), dtype=np.uint8)
        self.assertEqual(predict_image(noise)['status'], 'no_object')
        for color in (0, 128, 255):
            self.assertEqual(predict_image(Image.new('L', (40,40), color))['status'], 'no_object')
        self.assertIsNone(prepare_image(Image.new('RGBA', (40,40))))
        with self.assertRaises(FileNotFoundError): predict_image('/does/not/exist.png')
        with self.assertRaises(InvalidImageError): predict_image(io.BytesIO(b'not an image'))

    def test_mapping_and_top3(self):
        data = load_model(); model = data['model']
        self.assertEqual(data['class_names'], json.loads((ROOT / '01_Data_Preparation/class_names.json').read_text()))
        np.testing.assert_array_equal(model.classes_, np.arange(8))
        result = predict_image(self.x[0]); entries = result['top3']
        self.assertEqual(result['status'], 'ok')
        self.assertEqual(entries[0]['class_index'], result['class_index'])
        self.assertEqual(entries[0]['class_name'], result['predicted_class'])
        self.assertEqual(result['class_index'], int(model.predict(extract_hog_features(self.x[0]))[0]))
        self.assertEqual(len({e['class_index'] for e in entries}), 3)
        self.assertGreaterEqual(entries[1]['score'], entries[2]['score'])

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name, image, status in [('sketch.png', self.x[0], 'ok'), ('blank.png', np.full((28,28),255,dtype=np.uint8), 'no_object')]:
                path = Path(tmp) / name; Image.fromarray(image).save(path)
                p = subprocess.run([sys.executable, str(ROOT / '03_Classification/inference.py'), str(path)], cwd=tmp, capture_output=True, text=True)
                self.assertEqual(p.returncode, 0, p.stderr)
                self.assertEqual(ast.literal_eval(p.stdout)['status'], status)
            bad = Path(tmp) / 'bad.png'; bad.write_text('bad')
            for path in (bad, Path(tmp) / 'missing.png'):
                p = subprocess.run([sys.executable, str(ROOT / '03_Classification/inference.py'), str(path)], cwd=tmp, capture_output=True, text=True)
                self.assertNotEqual(p.returncode, 0)
                self.assertEqual(len(p.stderr.splitlines()), 1)


if __name__ == '__main__': unittest.main()
