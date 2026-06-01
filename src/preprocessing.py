import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


def preprocess_data():

    # Load dataset
    df = pd.read_csv("data/employee_salary.csv")

    print("Dataset Loaded Successfully")
    print(f"Shape: {df.shape}")

    # Handle missing values if any
    df.dropna(inplace=True)

    # Encode Education column
    encoder = LabelEncoder()

    df["Education"] = encoder.fit_transform(df["Education"])

    # Save encoder for inference
    os.makedirs("artifacts", exist_ok=True)
    joblib.dump(encoder, "artifacts/education_encoder.pkl")

    # Features and Target
    X = df.drop("SalaryClass", axis=1)

    y = df["SalaryClass"]

    # Train Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Create processed data folder
    os.makedirs("processed_data", exist_ok=True)

    # Save datasets
    joblib.dump(X_train, "processed_data/X_train.pkl")
    joblib.dump(X_test, "processed_data/X_test.pkl")

    joblib.dump(y_train, "processed_data/y_train.pkl")
    joblib.dump(y_test, "processed_data/y_test.pkl")

    print("\nPreprocessing Completed Successfully")

    print(f"X_train Shape: {X_train.shape}")
    print(f"X_test Shape: {X_test.shape}")

    print("\nFiles Saved Successfully")


if __name__ == "__main__":
    preprocess_data()