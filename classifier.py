"""
Project 2: Data Classification Using AI
DecodeLabs Industrial Training Kit - Batch 2026

Goal: Build a basic classification model using a small dataset (Iris).

Pipeline (IPO Framework from the brief):
  INPUT   -> Load Iris dataset, inspect it, scale features (StandardScaler)
  PROCESS -> Train/Test split, train a K-Nearest Neighbors classifier
  OUTPUT  -> Predict on test set, evaluate with Confusion Matrix & F1 Score

Algorithm: K-Nearest Neighbors (KNN)
  "Similar things exist in close proximity" -- a new flower is classified
  by majority vote among its 'k' closest neighbors in feature space.
"""

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, f1_score


def load_and_understand_data():
    """STEP 1: Load and understand the dataset (Iris Benchmark)."""
    iris = load_iris()
    X, y = iris.data, iris.target
    class_names = iris.target_names
    feature_names = iris.feature_names

    print("=" * 60)
    print("STEP 1: LOAD & UNDERSTAND THE DATASET")
    print("=" * 60)
    print(f"Samples: {X.shape[0]}")
    print(f"Features ({X.shape[1]}): {feature_names}")
    print(f"Classes ({len(class_names)}): {list(class_names)}")
    print()

    return X, y, class_names, feature_names


def split_data(X, y):
    """STEP 2: Split data into training and testing sets (80/20, shuffled)."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,      # 80% train, 20% test
        random_state=42,    # reproducible shuffle
        stratify=y,         # keep class balance equal in both sets
    )

    print("=" * 60)
    print("STEP 2: TRAIN / TEST SPLIT")
    print("=" * 60)
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples:  {len(X_test)}")
    print()

    return X_train, X_test, y_train, y_test


def scale_features(X_train, X_test):
    """The Gatekeeper Rule: scale features so no single feature dominates
    distance calculations (mean = 0, variance = 1)."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)   # fit ONLY on training data
    X_test_scaled = scaler.transform(X_test)          # apply same scaling to test data
    return X_train_scaled, X_test_scaled


def train_model(X_train, y_train, n_neighbors=5):
    """STEP 3: Apply a simple classification algorithm (KNN)."""
    print("=" * 60)
    print("STEP 3: TRAIN THE MODEL (K-Nearest Neighbors)")
    print("=" * 60)
    print(f"Using k = {n_neighbors} neighbors")

    model = KNeighborsClassifier(n_neighbors=n_neighbors)  # INSTANTIATE
    model.fit(X_train, y_train)                            # FIT (memorize the map)
    print("Model trained successfully.\n")

    return model


def evaluate_model(model, X_test, y_test, class_names):
    """STEP 4: Output validation - go beyond raw accuracy."""
    predictions = model.predict(X_test)  # PREDICT

    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions, average="macro")
    cm = confusion_matrix(y_test, predictions)

    print("=" * 60)
    print("STEP 4: OUTPUT VALIDATION")
    print("=" * 60)
    print(f"Accuracy: {accuracy:.2%}")
    print(f"F1 Score (macro avg): {f1:.4f}")
    print()
    print("Confusion Matrix:")
    print(f"(rows = actual, columns = predicted) -> {list(class_names)}")
    print(cm)
    print()
    print("Classification Report:")
    print(classification_report(y_test, predictions, target_names=class_names))

    return accuracy, f1, cm


def predict_new_sample(model, scaler, sample, class_names):
    """Bonus: classify a brand-new, unseen flower measurement."""
    sample_scaled = scaler.transform([sample])
    prediction = model.predict(sample_scaled)[0]
    print("=" * 60)
    print("BONUS: CLASSIFYING A NEW, UNSEEN SAMPLE")
    print("=" * 60)
    print(f"Input measurements (sepal_len, sepal_wid, petal_len, petal_wid): {sample}")
    print(f"Predicted class: {class_names[prediction]}")
    print()


def main():
    X, y, class_names, feature_names = load_and_understand_data()
    X_train, X_test, y_train, y_test = split_data(X, y)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = train_model(X_train_scaled, y_train, n_neighbors=5)
    evaluate_model(model, X_test_scaled, y_test, class_names)

    # Try classifying a new, never-seen-before flower
    new_flower = [5.1, 3.5, 1.4, 0.2]
    predict_new_sample(model, scaler, new_flower, class_names)


if __name__ == "__main__":
    main()
