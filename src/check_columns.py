import pandas as pd

df = pd.read_csv("data/processed_dataset.csv")
print("✅ Columns in your dataset:")
print(df.columns.tolist())
