
import numpy as np
import joblib

def predict_new_data(X_new, feature="HOG", folder="."):
    """
    X_new: feature array with the same columns used during training.
    feature: Pixel, HOG, or Shape.
    folder: folder containing the saved model and scaler.
    """
    scaler = joblib.load(f"{folder}/{feature}_scaler.pkl")
    model = joblib.load(f"{folder}/{feature}_kmeans.pkl")

    X_scaled = scaler.transform(X_new)
    return model.predict(X_scaled)

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True,
                        help="Path to a .npy feature file")
    parser.add_argument("--feature", required=True,
                        choices=["Pixel", "HOG", "Shape"])
    parser.add_argument("--folder", default=".")

    args = parser.parse_args()

    X_new = np.load(args.input)
    predictions = predict_new_data(
        X_new, args.feature, args.folder
    )

    print("Predicted clusters:", predictions)
    np.save("new_data_clusters.npy", predictions)
    print("Saved to new_data_clusters.npy")
