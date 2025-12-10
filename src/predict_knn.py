import os
import argparse
import joblib
import numpy as np
from sklearn.datasets import load_iris


def load_model(model_path: str):
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found at {model_path}. Train it first using src/train_knn.py."
        )
    model = joblib.load(model_path)
    return model


def load_metadata():
    """
    Load Iris metadata (target names and feature names)
    so we can display human-readable info.
    """
    data = load_iris()
    return data.target_names, data.feature_names


def predict_class(model, features):
    """
    features: list or array of length 4
    """
    X = np.array([features])  # shape (1, 4)
    y_pred = model.predict(X)[0]
    y_proba = model.predict_proba(X)[0]
    return y_pred, y_proba


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Predict Iris flower species using trained KNN model."
    )
    parser.add_argument("--sepal_length", type=float, required=True,
                        help="Sepal length in cm")
    parser.add_argument("--sepal_width", type=float, required=True,
                        help="Sepal width in cm")
    parser.add_argument("--petal_length", type=float, required=True,
                        help="Petal length in cm")
    parser.add_argument("--petal_width", type=float, required=True,
                        help="Petal width in cm")

    args = parser.parse_args()

    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(BASE_DIR, "models", "iris_knn.pkl")

    model = load_model(model_path)
    target_names, feature_names = load_metadata()

    features = [
        args.sepal_length,
        args.sepal_width,
        args.petal_length,
        args.petal_width,
    ]

    pred_class_index, proba = predict_class(model, features)
    pred_class_name = target_names[pred_class_index]

    print("\nInput features:")
    for name, value in zip(feature_names, features):
        print(f"  {name}: {value}")

    print(f"\nPredicted class: {pred_class_name}")
    print("Class probabilities:")
    for cls_name, p in zip(target_names, proba):
        print(f"  {cls_name}: {p:.4f}")
