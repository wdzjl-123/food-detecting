import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Load the data
file_path = "/home/ps/深度学习/ultralytics/model_performance_summary.csv"
df = pd.read_csv(file_path)

# Set up the plot
plt.style.use("seaborn-v0_8-whitegrid")
fig, ax = plt.subplots(figsize=(14, 8))

# Set position of bar on X axis
ind = np.arange(len(df["experiment_name"]))
width = 0.35

# Plotting
bar1 = ax.bar(ind - width / 2, df["best_val_miou"], width, label="Best Validation mIoU", color="skyblue")
bar2 = ax.bar(ind + width / 2, df["final_test_miou"], width, label="Final Test mIoU", color="dodgerblue")

# Add some text for labels, title and axes ticks
ax.set_ylabel("mIoU Score", fontsize=14)
ax.set_title("Model Performance Summary", fontsize=16)
ax.set_xticks(ind)
ax.set_xticklabels(df["experiment_name"], rotation=45, ha="right", fontsize=12)
ax.legend()

# Add labels on top of the bars
for bar in bar1:
    yval = bar.get_height()
    ax.text(bar.get_x() + bar.get_width() / 2.0, yval + 0.005, f"{yval:.4f}", ha="center", va="bottom", fontsize=10)

for bar in bar2:
    yval = bar.get_height()
    ax.text(bar.get_x() + bar.get_width() / 2.0, yval + 0.005, f"{yval:.4f}", ha="center", va="bottom", fontsize=10)

ax.set_ylim(0, df["best_val_miou"].max() * 1.1)
plt.tight_layout()

# Save the plot
output_path = "/home/ps/深度学习/ultralytics/model_performance_summary.png"
plt.savefig(output_path)

print(f"Chart saved to {output_path}")
