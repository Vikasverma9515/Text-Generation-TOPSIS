import numpy as np
import pandas as pd

# Display all columns without truncation
pd.set_option("display.max_columns", None)
pd.set_option("display.width", None)

data = pd.DataFrame(
    {
        "Quality": [6.5, 7.5, 5.5, 4.0, 8.0],
        "Perplexity": [32.45, 26.78, 68.92, 55.30, 5.87],
        "Time": [4.85, 9.73, 5.42, 0.45, 7.65],
        "Size": [500, 650, 330, 240, 500],
        "Consistency": [6.5, 7.5, 5.5, 4.0, 8.0],
    },
    index=["GPT-2", "GPT-Neo 125M", "DistilGPT-2", "T5-Small", "GPT-2 Fine-Tuned"],
)

# Weights (sum = 1)
weights = np.array([0.30, 0.25, 0.15, 0.10, 0.20])

# Impacts: + benefit, - cost
impacts = ["+", "-", "-", "-", "+"]

# Normalize
norm = data / np.sqrt((data**2).sum())

# Weighted normalized matrix
weighted = norm * weights

# Ideal best & worst
ideal_best = []
ideal_worst = []

for i, col in enumerate(weighted.columns):
    if impacts[i] == "+":
        ideal_best.append(weighted[col].max())
        ideal_worst.append(weighted[col].min())
    else:
        ideal_best.append(weighted[col].min())
        ideal_worst.append(weighted[col].max())

ideal_best = np.array(ideal_best)
ideal_worst = np.array(ideal_worst)

# Distances
dist_best = np.sqrt(((weighted - ideal_best) ** 2).sum(axis=1))
dist_worst = np.sqrt(((weighted - ideal_worst) ** 2).sum(axis=1))

# TOPSIS score
scores = dist_worst / (dist_best + dist_worst)

data["TOPSIS Score"] = scores
data["Rank"] = data["TOPSIS Score"].rank(ascending=False)

print(data.sort_values("Rank"))
