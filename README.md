# Project 2: Data Classification Using AI 🌸

**DecodeLabs Industrial Training Kit | Batch 2026**

---

## 📌 Overview

A supervised learning model that classifies Iris flowers into one of three species using the **K-Nearest Neighbors (KNN)** algorithm. This is the predictive phase of the internship — moving from simple rules to a machine that **learns patterns from data** and categorizes new information based on what it has learned.

---

## 🎯 Goal

Build a basic classification model using a small dataset (the Iris benchmark).

---

## ✅ Key Requirements Met

| Requirement | Implementation |
|---|---|
| Load and understand a dataset | Iris dataset — 150 samples, 4 features, 3 classes |
| Split data into training and testing sets | 80/20 split, shuffled, stratified |
| Apply a simple classification algorithm | KNeighborsClassifier (k=5) |

---

## ⚙️ Full Pipeline (IPO Framework)

```
INPUT          →       PROCESS         →      OUTPUT
─────────────────────────────────────────────────────
Iris Dataset          Train/Test Split        Confusion Matrix
Feature Scaling       KNN Algorithm (k=5)     F1 Score
                                              New Sample Prediction
```

### Step-by-step

**Step 1 — Load & Understand Data**
- 150 samples, balanced (50 per class)
- 4 features: sepal length, sepal width, petal length, petal width
- 3 classes: setosa, versicolor, virginica

**Step 2 — Train/Test Split (80/20)**
- 120 samples for training, 30 for testing
- `stratify=y` keeps class balance equal in both sets
- `random_state=42` makes results reproducible

**Step 3 — Feature Scaling (The Gatekeeper Rule)**
- `StandardScaler` normalizes features to mean=0, variance=1
- Prevents larger-scale features from dominating KNN distance calculations
- Scaler fitted on training data only — then applied to test data (no data leakage)

**Step 4 — Train KNN Model**
- `KNeighborsClassifier(n_neighbors=5)`
- Proximity Principle: a new flower is classified by majority vote among its 5 closest neighbors in feature space

**Step 5 — Evaluate (beyond raw accuracy)**
- Confusion Matrix — reveals which classes are being confused
- F1 Score — the harmonic mean of precision and recall (avoids the "accuracy mirage")
- Full classification report per class

---

## 🚀 How to Run

```bash
pip install -r requirements.txt
python classifier.py
```

---

## 📸 Output Screenshot

![Project 2 - Classifier Terminal Output](classifier_output.png)

**What the screenshot shows:**
- **Confusion Matrix** — setosa and versicolor perfectly classified; 2 virginica samples confused as versicolor (expected — those two species are the most similar botanically ✅)
- **93% Accuracy** ✅
- **F1 Score 0.93** (macro avg) ✅
- **Bonus prediction** — new unseen flower `[5.1, 3.5, 1.4, 0.2]` correctly classified as **setosa** ✅

---

## 📊 Results

| Class | Precision | Recall | F1-Score |
|---|---|---|---|
| Setosa | 1.00 | 1.00 | 1.00 |
| Versicolor | 0.83 | 1.00 | 0.91 |
| Virginica | 1.00 | 0.80 | 0.89 |
| **Overall** | **0.94** | **0.93** | **0.93** |

**Overall Accuracy: 93.3%**

---

## 🧠 Why KNN?

KNN (K-Nearest Neighbors) works on the **Proximity Principle** — similar things exist in close proximity. A new data point is classified by looking at the K nearest labeled points in the training data and taking a majority vote. It is simple, interpretable, and highly effective for small, balanced datasets like Iris.

---

## 🛠 Tech Stack

- Python 3.11
- scikit-learn 1.6.1
- numpy

---

## ✍️ Author

Aliza Mazher — AI Engineering Intern, DecodeLabs (Batch 2026)
