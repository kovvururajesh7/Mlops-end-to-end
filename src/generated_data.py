import pandas as pd
import numpy as np

# For reproducibility
np.random.seed(42)

# Number of records
num_records = 500

# Generate synthetic features
age = np.random.randint(21, 60, num_records)

experience = np.random.randint(0, 35, num_records)

education = np.random.choice(
    ["Bachelor", "Master", "PhD"],
    size=num_records,
    p=[0.6, 0.3, 0.1]
)

projects = np.random.randint(1, 20, num_records)

performance_score = np.random.randint(40, 100, num_records)

# Create target variable
salary_class = []

for exp, perf, edu in zip(experience, performance_score, education):

    score = 0

    if exp > 10:
        score += 1

    if perf > 75:
        score += 1

    if edu in ["Master", "PhD"]:
        score += 1

    if score >= 2:
        salary_class.append(1)  # High Salary
    else:
        salary_class.append(0)  # Low Salary

# Create DataFrame
df = pd.DataFrame({
    "Age": age,
    "Experience": experience,
    "Education": education,
    "Projects": projects,
    "PerformanceScore": performance_score,
    "SalaryClass": salary_class
})

# Create data folder if not exists
import os

os.makedirs("data", exist_ok=True)

# Save dataset
df.to_csv("data/employee_salary.csv", index=False)

print("Dataset generated successfully!")
print(f"Shape: {df.shape}")

print("\nFirst 5 Rows:")
print(df.head())