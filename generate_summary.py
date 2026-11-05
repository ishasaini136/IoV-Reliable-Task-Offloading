
import pandas as pd

df = pd.read_csv("results/baseline_comparison.csv")

columns = [
    "algorithm",
    "average_reward",
    "average_task_reliability",
    "average_delay",
    "average_energy",
    "success_rate"
]

summary = df[columns].copy()

summary.columns = [
    "Algorithm",
    "Average Reward",
    "Average Reliability",
    "Average Delay",
    "Average Energy",
    "Success Rate (%)"
]

summary.to_csv("results/baseline_summary.csv", index=False)

print("\nFINAL BASELINE SUMMARY\n")
print(summary.to_string(index=False))

print("\nSaved: results/baseline_summary.csv")
