import pandas as pd
import joblib
import numpy as np

print("📂 Loading dataset and trained model...")

# Load processed dataset
df = pd.read_csv("data/processed_dataset.csv")

# Load your trained model
model = joblib.load("models/price_predictor.pkl")

# Use the same feature columns as the model was trained with
try:
    trained_columns = model.feature_names_in_
    X = df[trained_columns].copy()
except AttributeError:
    print("⚠️ Model doesn't have 'feature_names_in_' attribute, using numeric columns only.")
    X = df.select_dtypes(include=['number'])

# 🔧 Clean the data — convert non-numeric to NaN, then fill with 0
X = X.apply(pd.to_numeric, errors='coerce').fillna(0)

print("💰 Predicting player prices using trained model...")
df["Predicted_Price"] = model.predict(X)

# Save updated dataset
df.to_csv("data/processed_dataset.csv", index=False)
print("✅ Added 'Predicted_Price' column to dataset and saved it successfully!")
