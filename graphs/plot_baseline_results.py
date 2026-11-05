
import os
import pandas as pd
import matplotlib.pyplot as plt

# Load baseline comparison results
df = pd.read_csv("results/baseline_comparison.csv")

os.makedirs("graphs", exist_ok=True)

# Metrics to compare
metrics = {
    "average_reward": "Average Reward",
    "average_task_reliability": "Average Task Reliability",
    "average_delay": "Average Delay",
    "average_energy": "Average Energy",
    "success_rate": "Success Rate (%)"
}

for column, title in metrics.items():

    plt.figure(figsize=(9, 5))

    plt.bar(df["algorithm"], df[column])

    plt.title(f"Baseline Comparison - {title}")
    plt.xlabel("Algorithm")
    plt.ylabel(title)

    plt.xticks(rotation=20)
    plt.grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()

    filename = f"graphs/{column}_comparison.png"

    plt.savefig(filename, dpi=300)
    plt.close()

    print(f"Saved: {filename}")

print("\nAll baseline comparison graphs generated successfully!")
