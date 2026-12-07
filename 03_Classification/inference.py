"""Classify sketches with the saved HOG model."""
import os
import sys
from functools import lru_cache

import joblib
import numpy as np

from preprocessing import InvalidImageError, hog_features, prepare_image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "best_pattern_recognition_model.joblib")


def extract_hog_features(image):
    prepared = prepare_image(image)
    return None if prepared is None else hog_features(prepared).reshape(1, -1)


@lru_cache(maxsize=1)
def load_model():
    data = joblib.load(MODEL_PATH)
    if data["feature_type"] != "HOG":
        raise ValueError("The selected model does not use HOG.")
    return data


def predict_image(source):
    features = extract_hog_features(source)
    if features is None:
        return {"status": "no_object", "predicted_class": None, "class_index": None,
                "message": "no object detected", "top3": [], "score_type": "decision_function"}
    return classify_features(features)


def classify_features(features):
    """Classify a feature row and retain predict-first raw score ranking."""
    data = load_model()
    model, names = data['model'], data['class_names']
    predicted = int(model.predict(features)[0])
    scores = np.asarray(model.decision_function(features))[0]
    classes = np.asarray(model.classes_)
    ranked = sorted(range(len(classes)), key=lambda i: -scores[i])
    primary = int(np.flatnonzero(classes == predicted)[0])
    indices = [primary] + [i for i in ranked if i != primary][:2]
    top3 = [{'class_name': str(names[int(classes[i])]), 'class_index': int(classes[i]),
             'score': float(scores[i])} for i in indices]
    return {'status': 'ok', 'predicted_class': str(names[predicted]), 'class_index': predicted,
            'message': 'object detected', 'top3': top3, 'score_type': 'decision_function'}


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('Usage: python inference.py image_path')
    else:
        try:
            print(predict_image(sys.argv[1]))
        except (FileNotFoundError, InvalidImageError) as exc:
            print(str(exc), file=sys.stderr)
            sys.exit(1)
