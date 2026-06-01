from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

# Create FastAPI app
app = FastAPI(
    title="Employee Salary Prediction API",
    description="Predict whether an employee belongs to High Salary or Low Salary class",
    version="1.0"
)

# Load model and encoder
model = joblib.load("models/model.pkl")
encoder = joblib.load("artifacts/education_encoder.pkl")


# Input Schema
class EmployeeData(BaseModel):
    Age: int
    Experience: int
    Education: str
    Projects: int
    PerformanceScore: int


@app.get("/")
def home():
    return {
        "message": "Employee Salary Prediction API is running"
    }


@app.post("/predict")
def predict(data: EmployeeData):

    # Convert Education into encoded value
    education_encoded = encoder.transform([data.Education])[0]

    # Create dataframe
    input_df = pd.DataFrame([{
        "Age": data.Age,
        "Experience": data.Experience,
        "Education": education_encoded,
        "Projects": data.Projects,
        "PerformanceScore": data.PerformanceScore
    }])

    # Prediction
    prediction = model.predict(input_df)[0]

    # Probability
    probability = model.predict_proba(input_df)[0][1]

    return {
        "prediction": int(prediction),
        "salary_class": "High Salary" if prediction == 1 else "Low Salary",
        "probability": round(float(probability), 4)
    }

