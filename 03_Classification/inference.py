
import os
import joblib
import numpy as np

from PIL import Image, ImageOps
from skimage.feature import hog


# Model configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "best_pattern_recognition_model.joblib"
)

IMAGE_SIZE = (28, 28)

HOG_PARAMS = {
    "orientations": 9,
    "pixels_per_cell": (7, 7),
    "cells_per_block": (2, 2),
    "block_norm": "L2-Hys",
}


def extract_hog_features(image):
    """
    Convert image to grayscale, resize it,
    and extract HOG features.
    """

    image = ImageOps.exif_transpose(image)
    image = image.convert("L")
    image = image.resize(IMAGE_SIZE)

    image_array = np.asarray(image)

    features = hog(
        image_array,
        orientations=HOG_PARAMS["orientations"],
        pixels_per_cell=HOG_PARAMS["pixels_per_cell"],
        cells_per_block=HOG_PARAMS["cells_per_block"],
        block_norm=HOG_PARAMS["block_norm"],
        visualize=False,
        feature_vector=True
    )

    if len(features) != 324:
        raise ValueError(
            f"Expected 324 HOG features, got {len(features)}"
        )

    return features.reshape(1, -1)


def load_model():
    data = joblib.load(MODEL_PATH)

    if data["feature_type"] != "HOG":
        raise ValueError("The selected model does not use HOG.")

    return data


def predict_image(image_path):
    """
    Predict the class of a sketch image.
    """

    model_data = load_model()
    model = model_data["model"]

    with Image.open(image_path) as image:
        features = extract_hog_features(image)

    prediction = model.predict(features)[0]

    class_names = model_data["class_names"]

    if isinstance(prediction, (int, np.integer)):
        predicted_label = class_names[int(prediction)]
    else:
        predicted_label = str(prediction)

    return {
        "predicted_class": str(predicted_label),
        "class_index": int(prediction)
        if isinstance(prediction, (int, np.integer))
        else None
    }


if __name__ == "__main__":

    import sys

    if len(sys.argv) < 2:
        print("Usage: python inference.py image_path")
    else:
        result = predict_image(sys.argv[1])
        print(result)
