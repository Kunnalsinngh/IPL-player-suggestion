# src/train_model.py
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np
import os

print("📂 Loading processed dataset...")
data = pd.read_csv(r"c:\Users\user\OneDrive\Desktop\crickscout\data\processed_dataset.csv")

# Drop obviously non-numeric or name columns
non_numeric_cols = ['Players', 'Player_Name', 'Best_Match', 'Best_Bowling_Match']
for col in non_numeric_cols:
    if col in data.columns:
        data = data.drop(columns=[col])

# Ensure all columns are numeric
data = data.apply(pd.to_numeric, errors='coerce')
data = data.fillna(0)

# Separate features and target
X = data.drop(columns=['Sold_numeric'])
y = data['Sold_numeric']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("🧠 Training Random Forest model...")
model = RandomForestRegressor(n_estimators=300, random_state=42)
model.fit(X_train, y_train)

# Evaluate model
y_pred = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f"✅ Model trained successfully!")
print(f"RMSE: {rmse:.2f}")
print(f"R² Score: {r2:.2f}")

# ---- Step 2: Cross-validation ----
kf = KFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(model, X, y, cv=kf, scoring='r2')
print(f"📊 Cross-Validation R² Scores: {cv_scores}")
print(f"📈 Average CV R² Score: {cv_scores.mean():.3f}")

# Save model
os.makedirs(r"c:\Users\user\OneDrive\Desktop\crickscout\models", exist_ok=True)
joblib.dump(model, r"c:\Users\user\OneDrive\Desktop\crickscout\models\price_predictor.pkl")
print("💾 Model saved at: models/price_predictor.pkl")
