
import pandas as pd
import matplotlib.pyplot as plt
import os

# Create folder for RL graphs
os.makedirs("results/rl_graph", exist_ok=True)

# Read CSV files
dqn = pd.read_csv("results/dqn_results.csv")
a3c = pd.read_csv("results/a3c_training.csv")
ppo = pd.read_csv("results/ppo_training_results.csv")

# Store algorithms
algorithms = {
    "DQN": dqn,
    "A3C": a3c,
    "PPO": ppo
}

# Metrics for comparison
metrics = [
    "reward",
    "average_task_reliability",
    "average_delay",
    "average_energy",
    "success_rate"
]

# Calculate average values
comparison = pd.DataFrame()

for name, data in algorithms.items():
    comparison[name] = data[metrics].mean()

# Convert DQN success rate into fraction
if comparison.loc["success_rate", "DQN"] > 1:
    comparison.loc["success_rate", "DQN"] /= 100

# Display comparison table
print("\nRL Algorithm Comparison\n")
print(comparison.round(4))

# Save comparison table
comparison.to_csv("results/rl_graph/rl_comparison.csv")

# Generate comparison graphs
for metric in metrics:

    plt.figure(figsize=(7, 5))

    values = comparison.loc[metric]

    plt.bar(values.index, values.values)

    plt.title(metric.replace("_", " ").title())
    plt.xlabel("RL Algorithms")
    plt.ylabel("Average Value")

    plt.tight_layout()

    plt.savefig("results/rl_graph/" + metric + "_comparison.png")

    plt.show()

print("\nComparison completed successfully!")
