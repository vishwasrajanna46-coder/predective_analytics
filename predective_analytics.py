# ============================================
# Predictive Analytics Using Historical Data
# Linear Regression Model
# ============================================

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ============================================
# Load Dataset
# ============================================

print("Loading Dataset...")

import os

current_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(current_dir, "sales.csv")

print("Looking for CSV at:", csv_path)

df = pd.read_csv(csv_path)

print("\nDataset Loaded Successfully!\n")

print(df.head())

# ============================================
# Check Missing Values
# ============================================

print("\nMissing Values:\n")
print(df.isnull().sum())

df = df.dropna()

# ============================================
# Convert Date Column
# ============================================

df["Date"] = pd.to_datetime(df["Date"])

# Feature Engineering

df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month

# Numeric Time Feature

df["Time"] = np.arange(len(df))

# ============================================
# Features & Target
# ============================================

X = df[["Time"]]

y = df["Sales"]

# ============================================
# Split Dataset
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ============================================
# Train Model
# ============================================

print("\nTraining Linear Regression Model...")

model = LinearRegression()

model.fit(X_train, y_train)

print("Training Completed!")

# ============================================
# Prediction
# ============================================

y_pred = model.predict(X_test)

# ============================================
# Evaluation
# ============================================

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

print("\n============== MODEL PERFORMANCE ==============")

print(f"MAE  : {mae:.2f}")

print(f"MSE  : {mse:.2f}")

print(f"RMSE : {rmse:.2f}")

print(f"R² Score : {r2:.4f}")

print("===============================================\n")

# ============================================
# Future Prediction
# ============================================

future_time = pd.DataFrame({
    "Time": [36, 37, 38, 39, 40, 41]
})

future_sales = model.predict(future_time)

future_months = [
    "Jan-2026",
    "Feb-2026",
    "Mar-2026",
    "Apr-2026",
    "May-2026",
    "Jun-2026"
]

future_df = pd.DataFrame({
    "Month": future_months,
    "Predicted Sales": future_sales.astype(int)
})

print("Future Predictions\n")

print(future_df)

# ============================================
# Save Predictions
# ============================================

future_df.to_csv(
    "prediction_output.csv",
    index=False
)

print("\nPrediction file saved as prediction_output.csv")

# ============================================
# Plot Actual vs Predicted
# ============================================

plt.figure(figsize=(10,5))

plt.scatter(
    X_test["Time"],
    y_test,
    color="blue",
    label="Actual"
)

plt.scatter(
    X_test["Time"],
    y_pred,
    color="red",
    label="Predicted"
)

plt.title("Actual vs Predicted Sales")

plt.xlabel("Time")

plt.ylabel("Sales")

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig("sales_prediction.png")

plt.show()

print("\nGraph saved as sales_prediction.png")

# ============================================
# Trend Visualization
# ============================================

plt.figure(figsize=(12,5))

plt.plot(
    df["Time"],
    df["Sales"],
    marker="o",
    linewidth=2,
    label="Historical Sales"
)

future_x = np.arange(len(df), len(df)+6)

plt.plot(
    future_x,
    future_sales,
    marker="o",
    linestyle="--",
    linewidth=2,
    label="Forecast"
)

plt.xlabel("Time")

plt.ylabel("Sales")

plt.title("Historical Sales & Future Forecast")

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.show()

print("\nProject Completed Successfully!")