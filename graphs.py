import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

models = ["GPT-2", "GPT-Neo 125M", "DistilGPT-2", "T5-Small", "GPT-2 Fine-Tuned"]

# Actual TOPSIS scores from topsis.py
topsis_scores = [0.570074, 0.539816, 0.268228, 0.406655, 0.706873]

# -------------------------------
# BAR CHART: TOPSIS Scores
# -------------------------------
plt.figure(figsize=(10, 6))
colors = ["#3498db", "#2ecc71", "#e74c3c", "#f39c12", "#9b59b6"]
bars = plt.bar(models, topsis_scores, color=colors)
plt.xticks(rotation=30, ha="right")
plt.ylabel("TOPSIS Score")
plt.title("TOPSIS Scores of Text Generation Models")
plt.ylim(0, 1)

# Add value labels on bars
for bar, score in zip(bars, topsis_scores):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.02,
        f"{score:.3f}",
        ha="center",
        va="bottom",
        fontsize=10,
    )

plt.tight_layout()
plt.savefig("images/topsis_bar.png", dpi=150)
print("Saved: images/topsis_bar.png")
plt.show()

# -------------------------------
# RADAR CHART: Criteria Comparison
# -------------------------------
criteria = ["Quality", "Perplexity", "Time", "Size", "Consistency"]

data = {
    "GPT-2": [6.5, 32.45, 4.85, 500, 6.5],
    "GPT-Neo 125M": [7.5, 26.78, 9.73, 650, 7.5],
    "DistilGPT-2": [5.5, 68.92, 5.42, 330, 5.5],
    "T5-Small": [4.0, 55.30, 0.45, 240, 4.0],
    "GPT-2 Fine-Tuned": [8.0, 5.87, 7.65, 500, 8.0],
}

df = pd.DataFrame(data, index=criteria)

# Normalize values for radar chart
df_norm = df / df.max()

angles = np.linspace(0, 2 * np.pi, len(criteria), endpoint=False)
angles = np.concatenate([angles, [angles[0]]])

plt.figure(figsize=(10, 8))
ax = plt.subplot(111, polar=True)

colors = ["#3498db", "#2ecc71", "#e74c3c", "#f39c12", "#9b59b6"]
for i, model in enumerate(df_norm.columns):
    values = df_norm[model].values
    values = np.concatenate([values, [values[0]]])
    ax.plot(angles, values, label=model, color=colors[i], linewidth=2)
    ax.fill(angles, values, alpha=0.1, color=colors[i])

ax.set_thetagrids(angles[:-1] * 180 / np.pi, criteria)
plt.title("Radar Chart of Model Performance", y=1.08)
plt.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1))
plt.tight_layout()
plt.savefig("images/radar_chart.png", dpi=150)
print("Saved: images/radar_chart.png")
plt.show()

print("\nAll graphs generated successfully!")
