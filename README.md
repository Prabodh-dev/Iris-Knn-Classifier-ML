# Iris Flower Classification using K-Nearest Neighbors (KNN)

A simple but complete Machine Learning project that classifies **Iris flowers** into three species using the **K-Nearest Neighbors (KNN)** algorithm.

This project is designed to:

- Understand classification with KNN
- Learn train/test splitting and evaluation
- Save & load ML models
- Build a small CLI tool for predictions

---

## 🧠 Problem Statement

Given the measurements of an Iris flower:

- Sepal length (cm)
- Sepal width (cm)
- Petal length (cm)
- Petal width (cm)

Predict its species:

- `setosa`
- `versicolor`
- `virginica`

---

## 📂 Project Structure

```text
iris-knn-classifier/
├─ models/
│  └─ iris_knn.pkl           # saved trained model (created after training)
├─ src/
│  ├─ train_knn.py           # script to train & evaluate KNN model
│  └─ predict_knn.py         # CLI tool to predict species from measurements
├─ README.md
├─ requirements.txt
└─ .gitignore
```
