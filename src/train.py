import os
import joblib
import mlflow
import mlflow.sklearn

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


def train_model():

    # Load Data
    X_train = joblib.load("processed_data/X_train.pkl")
    X_test = joblib.load("processed_data/X_test.pkl")

    y_train = joblib.load("processed_data/y_train.pkl")
    y_test = joblib.load("processed_data/y_test.pkl")

    # Create MLflow Experiment
    mlflow.set_experiment("Employee_Salary_Prediction")

    with mlflow.start_run():

        # Hyperparameters
        n_estimators = 100
        max_depth = 10
        random_state = 42

        # Log Parameters
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_param("random_state", random_state)

        # Model
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state
        )

        # Train
        model.fit(X_train, y_train)

        # Predictions
        y_pred = model.predict(X_test)

        # Metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        # Log Metrics
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("f1_score", f1)

        # Save Model Locally
        os.makedirs("models", exist_ok=True)

        joblib.dump(model, "models/model.pkl")

        # Log Model to MLflow
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model"
        )

        print("\nTraining Completed Successfully\n")

        print(f"Accuracy  : {accuracy:.4f}")
        print(f"Precision : {precision:.4f}")
        print(f"Recall    : {recall:.4f}")
        print(f"F1 Score  : {f1:.4f}")

        print("\nModel Saved:")
        print("models/model.pkl")


if __name__ == "__main__":
    train_model()