import os
import pandas as pd
import sys

# Allow Unicode output (for ₹ and emojis)
sys.stdout.reconfigure(encoding='utf-8')

print("📂 Loading processed dataset...")

# --- Locate dataset ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "..", "data", "processed_dataset.csv")

if not os.path.exists(DATA_PATH):
    print(f"❌ File not found at: {DATA_PATH}")
    sys.exit(1)

df = pd.read_csv(DATA_PATH)
print("✅ Dataset loaded successfully!\n")

# --- Role mapping ---
role_map = {
    "Batsman": 1,
    "Bowler": 2,
    "All-Rounder": 0,
    "Wicket Keeper": 3
}

def clean_numeric_column(col):
    return (
        col.astype(str)
        .str.replace(r'[^0-9.\-]', '', regex=True)
        .replace('', '0')
        .astype(float)
    )

def compute_fit_score(df, budget):
    performance_cols = [
        "Runs_Scored", "Batting_Average", "Batting_Strike_Rate",
        "Wickets_Taken", "Bowling_Average", "Economy_Rate"
    ]
    
    perf_data = df[performance_cols].apply(clean_numeric_column)
    df["Performance_Score"] = perf_data.mean(axis=1)
    df["Fit_Score"] = df["Performance_Score"] / (df["Predicted_Price"] + 1)
    
    # Filter players within budget (crore → lakh)
    df = df[df["Predicted_Price"] * 100 <= budget]
    df = df.sort_values(by="Fit_Score", ascending=False)
    return df

def recommend_by_role(role_input, budget):
    role_code = role_map.get(role_input)
    if role_code is None:
        print(f"⚠️ Role '{role_input}' not found. Available roles: {', '.join(role_map.keys())}")
        return

    role_df = df[df["Type"] == role_code].copy()
    if role_df.empty:
        print(f"🚫 No players found for role '{role_input}'!")
        return

    role_df = compute_fit_score(role_df, budget)
    role_df["Predicted Price (₹ Lakh)"] = (role_df["Predicted_Price"] * 100).round(2)
    role_df["Fit Score (%)"] = (role_df["Fit_Score"] / role_df["Fit_Score"].max() * 100).round(2)

    top_players = role_df.head(10)[["Players", "Predicted Price (₹ Lakh)", "Fit Score (%)"]]

    print(" Top Recommended Players:\n")
    print(top_players.to_string(index=False))


# --- MAIN EXECUTION ---
if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python recommend_best_players.py <budget> <role>")
        sys.exit(1)

    try:
        budget = float(sys.argv[1])
        role = sys.argv[2].strip()
        recommend_by_role(role, budget)
    except ValueError:
        print("❌ Invalid input. Please enter a numeric value for budget.")
