# merge_datasets.py
import pandas as pd
import numpy as np
from rapidfuzz import process, fuzz
import os

# --- Paths (adjust if needed) ---
base = r"C:\Users\user\OneDrive\Desktop\crickscout"
price_path = os.path.join(base, "data", "ipl2025.csv")
perf_path  = os.path.join(base, "data", "performance_data.csv")
out_path   = os.path.join(base, "data", "merged_dataset.csv")

# --- 1) Load files ---
df_price = pd.read_csv(price_path)
df_perf  = pd.read_csv(perf_path)

print("Loaded:")
print("  price rows:", len(df_price), "columns:", df_price.columns.tolist())
print("  perf  rows:", len(df_perf),  "columns:", df_perf.columns.tolist())

# --- 2) Basic cleaning of name columns ---
# normalize spaces and lower-case to increase matching quality
df_price['Players'] = df_price['Players'].astype(str).str.strip().str.lower()
df_perf['Player_Name'] = df_perf['Player_Name'].astype(str).str.strip().str.lower()

# --- 3) Choose performance row per player (most recent year) ---
# ensure Year numeric, then take last year per player
if 'Year' in df_perf.columns:
    df_perf['Year'] = pd.to_numeric(df_perf['Year'], errors='coerce')
    df_perf_recent = df_perf.sort_values('Year').groupby('Player_Name', as_index=False).last()
else:
    df_perf_recent = df_perf.copy()

print("Performance rows after picking most recent per player:", len(df_perf_recent))

# --- 4) Fuzzy match Players -> Player_Name ---
choices = df_perf_recent['Player_Name'].tolist()

matches = []
threshold = 85  # adjust if too strict/lenient

for name in df_price['Players']:
    res = process.extractOne(name, choices, scorer=fuzz.token_sort_ratio)
    if res and res[1] >= threshold:
        matches.append((name, res[0], res[1]))
    else:
        matches.append((name, None, None))

match_df = pd.DataFrame(matches, columns=['Players', 'Best_Match', 'Match_Score'])

# attach matches to price df
merged = df_price.merge(match_df, on='Players', how='left')

# merge performance columns from df_perf_recent using Best_Match
final = merged.merge(df_perf_recent, left_on='Best_Match', right_on='Player_Name', how='left', suffixes=('_price','_perf'))

# --- 5) Convert price columns to numeric (handle 'Cr', 'Lakh', commas etc.) ---
def parse_price(x):
    if pd.isna(x): 
        return np.nan
    if isinstance(x, (int, float)):
        return x
    s = str(x).strip()
    s = s.replace(',', '')
    # handle formats like "10 Cr" or "10 Crore"
    if any(token in s.lower() for token in ['cr', 'crore']):
        try:
            num = float(''.join(ch for ch in s if (ch.isdigit() or ch=='.')))
            return num * 100  # convert crore to lakhs (example convention)
        except:
            return np.nan
    if any(token in s.lower() for token in ['lakh', 'lac']):
        try:
            num = float(''.join(ch for ch in s if (ch.isdigit() or ch=='.')))
            return num
        except:
            return np.nan
    # try plain numeric
    try:
        return float(s)
    except:
        return np.nan

# create numeric versions
if 'Base' in final.columns:
    final['Base_numeric'] = final['Base'].apply(parse_price)
if 'Sold' in final.columns:
    final['Sold_numeric'] = final['Sold'].apply(parse_price)

# --- 6) Save merged csv for next steps ---
final.to_csv(out_path, index=False)
print("Saved merged dataset to:", out_path)

# --- 7) Summary counts for user inspection ---
matched_count = final['Best_Match'].notna().sum()
total = len(final)
print(f"Matches found: {matched_count} / {total} (threshold={threshold})")

# Save unmatched to inspect (optional)
unmatched = final[final['Best_Match'].isna()][['Players']].drop_duplicates()
unmatched_path = os.path.join(base, "data", "unmatched_players.csv")
unmatched.to_csv(unmatched_path, index=False)
print("Unmatched player list saved to:", unmatched_path)
