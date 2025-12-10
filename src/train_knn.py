import os
import joblib
import numpy as np

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


def load_data():
    """
    Load the Iris dataset from sklearn.
    Returns: X, y, target_names, feature_names
    """
    data = load_iris()
    X = data.data          # features
    y = data.target        # labels
    target_names = data.target_names
    feature_names = data.feature_names
    return X, y, target_names, feature_names


def train_knn(X, y, n_neighbors: int = 5):
    """
    Train a KNN classifier.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = KNeighborsClassifier(n_neighbors=n_neighbors)
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    print(f"KNN classifier with k = {n_neighbors}")
    print(f"Accuracy: {acc:.4f}")
    print("\nConfusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(report)

    return model


def save_model(model, model_path: str):
    """
    Save trained model to disk.
    """
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(model, model_path)
    print(f"\nModel saved to: {model_path}")


if __name__ == "__main__":
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(BASE_DIR, "models", "iris_knn.pkl")

    # 1. Load data
    X, y, target_names, feature_names = load_data()
    print("Loaded Iris dataset")
    print("Classes:", target_names)
    print("Features:", feature_names)

    # 2. Train model
    K = 5  # you can tune this later
    model = train_knn(X, y, n_neighbors=K)

    # 3. Save model
    save_model(model, model_path)
