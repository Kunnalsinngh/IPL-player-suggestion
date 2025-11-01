import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# === Paths ===
processed_data_path = r"C:\Users\user\OneDrive\Desktop\crickscout\data\processed_dataset.csv"
model_path = r"C:\Users\user\OneDrive\Desktop\crickscout\models\price_predictor.pkl"

print("📂 Loading dataset and model...")

# === Load dataset and model ===
df = pd.read_csv(processed_data_path)
loaded_obj = joblib.load(model_path)

# ✅ If saved as dict, extract actual model
if isinstance(loaded_obj, dict):
    model = loaded_obj["model"]
else:
    model = loaded_obj

# === Extract only numeric features (same as training step) ===
feature_cols = df.select_dtypes(include=['number']).columns.tolist()
if 'Sold_numeric' in feature_cols:
    feature_cols.remove('Sold_numeric')

# Check length match
n_model_features = len(model.feature_importances_)
n_data_features = len(feature_cols)

print(f"🧩 Model features: {n_model_features} | Dataset numeric features: {n_data_features}")

# 🔧 Align lengths
if n_model_features != n_data_features:
    # If mismatch, truncate or adjust automatically
    feature_cols = feature_cols[:n_model_features]
    print("⚠️ Adjusted feature list length to match model importances.")

# === Build feature importance dataframe ===
importances = model.feature_importances_
feature_importance_df = pd.DataFrame({
    'Feature': feature_cols,
    'Importance': importances
}).sort_values(by='Importance', ascending=False)

# === Display results ===
print("\n🏆 Top 10 Important Features:")
print(feature_importance_df.head(10))

# === Visualization ===
plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=feature_importance_df.head(15), palette='viridis')
plt.title("Top 15 Feature Importances for Player Price Prediction", fontsize=14)
plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()
