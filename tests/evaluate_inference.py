"""Evaluate image variants on a saved split; validation is the default."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '03_Classification'))
from inference import extract_hog_features, load_model


def split_data(split):
    x = np.load(ROOT / '01_Data_Preparation/X.npy')
    y = np.load(ROOT / '01_Data_Preparation/y.npy')
    indices = np.arange(len(y))
    train, temp = train_test_split(indices, test_size=.30, random_state=42, stratify=y)
    val, test = train_test_split(temp, test_size=.50, random_state=42, stratify=y[temp])
    selected = val if split == 'val' else test
    assert np.array_equal(x[selected], np.load(ROOT / f'01_Data_Preparation/splits/X_{split}.npy'))
    assert np.array_equal(y[selected], np.load(ROOT / f'01_Data_Preparation/splits/y_{split}.npy'))
    return x, y, selected


def drawings():
    names = json.loads((ROOT / '01_Data_Preparation/class_names.json').read_text())
    result = []
    for name in names:
        with (ROOT / f'01_Data_Preparation/raw/{name}.ndjson').open() as f:
            result.extend(json.loads(line)['drawing'] for line in f)
    return result


def render(drawing, size=256, scale=1, offset=(0, 0), width=3, transparent=False, inverted=False):
    image = Image.new('RGBA' if transparent else 'L', (size, size), (0, 0, 0, 0) if transparent else 255)
    pen = (0, 0, 0, 255) if transparent else 0
    draw = ImageDraw.Draw(image)
    for xs, ys in drawing:
        points = [(round(x * scale) + offset[0], round(y * scale) + offset[1]) for x, y in zip(xs, ys)]
        if len(points) == 1:
            draw.point(points[0], fill=pen)
        elif points:
            draw.line(points, fill=pen, width=width)
    return ImageOps.invert(image) if inverted else image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', choices=('val', 'test'), default='val')
    split = parser.parse_args().split
    x, y, indices = split_data(split)
    raw = drawings()
    assert len(raw) == len(x)
    conditions = [
        ('prepared 28x28', None), ('256px width 3', {}),
        ('512px half-size offset (10,10)', {'size': 512, 'scale': .5, 'offset': (10, 10)}),
        ('1024px offset (500,300)', {'size': 1024, 'offset': (500, 300)}),
        ('256px width 8', {'width': 8}), ('256px width 1', {'width': 1}),
        ('transparent RGBA', {'transparent': True}), ('inverted 256px', {'inverted': True}),
    ]
    model = load_model()['model']
    predictions = {}
    for name, options in conditions:
        features = []
        for idx in indices:
            image = x[idx] if options is None else render(raw[idx], **options)
            feature = extract_hog_features(image)
            if feature is None:
                raise ValueError(f'Blank image in {name}, index {idx}')
            features.append(feature[0])
        pred = model.predict(np.asarray(features))
        predictions[name] = pred
        print(f'{name}: {np.mean(pred == y[indices]):.4%}', flush=True)
    for name in ('transparent RGBA', 'inverted 256px'):
        print(f'Predictions differing from 256px width 3 ({name}): {np.count_nonzero(predictions[name] != predictions["256px width 3"])}', flush=True)


if __name__ == '__main__':
    main()
