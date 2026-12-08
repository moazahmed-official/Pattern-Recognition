"""Verify the saved Random Forest, or classify images with it.

    python verify_random_forest.py              # check the model on local data
    python verify_random_forest.py IMAGE ...    # classify sketch images

Works in the project folder and in the separate delivery package.
Loading a .joblib file runs code: only use the file from the project team.
"""
import hashlib
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from preprocessing import hog_features, prepare_image

HERE = Path(__file__).resolve().parent
MODEL = HERE / 'random_forest_model.joblib'
SHA256 = 'badbb405e2c8f50af9efe64c83af4d575f8132bb60a836959d329659577f1b50'
# The package carries its own copies; in the project the originals are used.
PACKAGED = (HERE / 'samples').is_dir()
SAMPLES = HERE / 'samples' if PACKAGED else HERE.parent / '06_Samples'
SPLITS = HERE / 'test_data' if PACKAGED else HERE.parent / '01_Data_Preparation/splits'


def classify(model, names, path):
    image = prepare_image(path)
    if image is None:
        return None, 0.0
    probabilities = model.predict_proba(hog_features(image).reshape(1, -1))[0]
    best = int(np.argmax(probabilities))
    return names[int(model.classes_[best])], float(probabilities[best])


def main(paths):
    if not MODEL.exists():
        sys.exit(f'Missing model file: {MODEL}')
    digest = hashlib.sha256(MODEL.read_bytes()).hexdigest()
    if digest != SHA256:
        sys.exit(f'Checksum mismatch, model not loaded: {digest}')
    saved = joblib.load(MODEL)
    model, names = saved['model'], saved['class_names']
    if paths:
        for path in paths:
            name, probability = classify(model, names, path)
            print(f'{path}: {name or "no object detected"} (probability {probability:.3f})')
        return

    assert saved['feature_type'] == 'HOG' and model.n_features_in_ == 324
    assert list(model.classes_) == list(range(len(names)))
    print(f'Model: {saved["algorithm"]}, {model.n_estimators} trees, HOG, classes {", ".join(names)}')

    images = np.load(SPLITS / 'X_test.npy')
    labels = np.load(SPLITS / 'y_test.npy')
    features = np.stack([hog_features(row.reshape(28, 28)) for row in images])
    predicted = model.predict(features)
    accuracy = accuracy_score(labels, predicted)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predicted, average='macro')
    weighted = precision_recall_fscore_support(labels, predicted, average='weighted')[2]
    print(f'Test split ({len(labels)} images): accuracy {accuracy:.4f}, macro precision {precision:.4f}, '
          f'macro recall {recall:.4f}, macro F1 {f1:.4f}')
    print(f'Stored in model file: accuracy {saved["test_accuracy"]:.4f}, weighted F1 {saved["test_weighted_f1"]:.4f}; '
          f'recomputed weighted F1 {weighted:.4f}')
    if not (np.isclose(accuracy, saved['test_accuracy']) and np.isclose(weighted, saved['test_weighted_f1'])):
        sys.exit('FAILED: results differ from the values stored with the model.')

    correct, wrong = 0, []
    files = sorted(SAMPLES.glob('*/*.png'))
    for path in files:
        name, _ = classify(model, names, path)
        if name == path.parent.name:
            correct += 1
        else:
            wrong.append(f'{path.name}->{name}')
    print(f'Sample images (illustrative, not an evaluation): {correct}/{len(files)} match their folder name')
    print('Mismatches:', ', '.join(wrong) or 'none')
    print('PASSED')


if __name__ == '__main__':
    main(sys.argv[1:])
