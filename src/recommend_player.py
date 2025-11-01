import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity
from rapidfuzz import process

print("📂 Loading processed dataset...")

# Load dataset
df = pd.read_csv("data/processed_dataset.csv")

# Ensure 'Players' column exists
if 'Players' not in df.columns:
    raise KeyError("❌ 'Players' column not found in dataset!")

# Select numeric columns only
numeric_df = df.select_dtypes(include=[np.number])

# Handle missing values (replace NaN or inf)
numeric_df = numeric_df.replace([np.inf, -np.inf], np.nan).fillna(0)

# 🔍 Scale features between 0 and 1 (important!)
scaler = MinMaxScaler()
scaled_features = scaler.fit_transform(numeric_df)

# ✅ Compute similarity
similarity_matrix = cosine_similarity(scaled_features)
print("✅ Similarity matrix computed successfully!")

# --- Recommendation function ---
def recommend_player(player_name, n=5):
    players = df["Players"].tolist()

    # 🧠 Fuzzy match player name
    best_match = process.extractOne(player_name, players, score_cutoff=60)
    if not best_match:
        print(f"❌ No close match found for '{player_name}'.")
        return

    matched_name, score, idx = best_match
    print(f"🔍 Interpreting input as: '{matched_name}' (match score: {score:.1f})")

    # Get player index
    player_index = df[df["Players"] == matched_name].index[0]
    sim_scores = list(enumerate(similarity_matrix[player_index]))

    # Sort by similarity (descending)
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

    # Pick top N similar players
    top_players = [(df.iloc[i[0]]["Players"], i[1]) for i in sim_scores[1:n+1]]

    print("\n🏏 Top similar players:")
    for p, s in top_players:
        print(f"  • {p} (similarity: {s:.2f})")

# Run interactively
if __name__ == "__main__":
    player_name = input("Enter player name: ")
    recommend_player(player_name)
