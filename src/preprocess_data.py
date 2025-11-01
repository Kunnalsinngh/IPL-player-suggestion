import pandas as pd
import os
from sklearn.preprocessing import LabelEncoder

# Paths
base_dir = os.path.dirname(os.path.dirname(__file__))
data_path = os.path.join(base_dir, "data", "merged_dataset.csv")
output_path = os.path.join(base_dir, "data", "processed_dataset.csv")

# Load merged dataset
df = pd.read_csv(data_path)
print(f"✅ Loaded merged dataset: {df.shape[0]} rows, {df.shape[1]} columns")

# -----------------------------
# STEP 1: Clean 'Sold' (price) column
# -----------------------------
def convert_price(value):
    if pd.isna(value):
        return None
    value = str(value).replace("₹", "").replace(",", "").strip()
    if "Cr" in value:
        return float(value.replace("Cr", "").strip()) * 100  # Convert Cr to Lakhs
    elif "L" in value:
        return float(value.replace("L", "").strip())
    else:
        try:
            return float(value)
        except:
            return None

df["Sold"] = df["Sold"].apply(convert_price)
print("💰 Converted price values to numeric (in Lakhs).")

# -----------------------------
# STEP 2: Drop unnecessary columns if any
# -----------------------------
drop_cols = ["Base"]  # optional
df = df.drop(columns=[col for col in drop_cols if col in df.columns])

# -----------------------------
# STEP 3: Handle missing values
# -----------------------------
# Fill numeric NaN with column mean, categorical with mode
for col in df.columns:
    if df[col].dtype in ['float64', 'int64']:
        df[col] = df[col].fillna(df[col].mean())
    else:
        df[col] = df[col].fillna(df[col].mode()[0])

print("🧹 Missing values handled.")

# -----------------------------
# STEP 4: Encode categorical columns
# -----------------------------
label_encoders = {}
for col in ["Team", "Type"]:
    if col in df.columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le
        print(f"🔠 Encoded column: {col}")

# -----------------------------
# STEP 5: Save processed dataset
# -----------------------------
df.to_csv(output_path, index=False)
print(f"✅ Processed dataset saved to: {output_path}")
print(f"Final columns: {list(df.columns)}")
