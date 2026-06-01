import json
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


def evaluate_model():

    # Load Model
    model = joblib.load("models/model.pkl")

    # Load Test Data
    X_test = joblib.load("processed_data/X_test.pkl")
    y_test = joblib.load("processed_data/y_test.pkl")

    # Predictions
    y_pred = model.predict(X_test)

    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)

    # Print Metrics
    print("\nModel Evaluation Results\n")

    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1 Score  : {f1:.4f}")

    print("\nConfusion Matrix:")
    print(cm)

    # Save Metrics
    metrics = {
        "accuracy": round(float(accuracy), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1_score": round(float(f1), 4)
    }

    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    print("\nMetrics saved to metrics.json")


if __name__ == "__main__":
    evaluate_model()