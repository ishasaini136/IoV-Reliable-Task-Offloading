import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# =========================================================
# PATHS
# Keep these three CSV files inside the "results" folder.
# =========================================================

RESULTS = "results"
OUTPUT = os.path.join(RESULTS, "final_comparison_graphs")
os.makedirs(OUTPUT, exist_ok=True)

FILES = {
    "RL": "rl_comparison.csv",
    "CONTROLLED": "controlled_policy_comparison_with_hybrid.csv",
    "BASELINE": "baseline_comparison.csv"
}

# =========================================================
# LOAD DATA
# =========================================================

def load_csv(filename):
    path = os.path.join(RESULTS, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing file: {path}\n"
            f"Place {filename} inside the results folder."
        )
    df = pd.read_csv(path)
    df.columns = df.columns.astype(str).str.strip()
    return df

rl_df = load_csv(FILES["RL"])
controlled_df = load_csv(FILES["CONTROLLED"])
baseline_df = load_csv(FILES["BASELINE"])

# The RL CSV stores metric names in its first column.
metric_column = rl_df.columns[0]
rl_df[metric_column] = rl_df[metric_column].astype(str).str.strip()
rl_df = rl_df.set_index(metric_column)

# Normalize names for matching.
baseline_df["algorithm"] = baseline_df["algorithm"].astype(str).str.strip()
controlled_df["policy"] = controlled_df["policy"].astype(str).str.strip()

ALGORITHMS = [
    "DQN", "A3C", "PPO",
    "HEFT", "FFY", "Reliable Offloading",
    "Hybrid Greedy"
]

COLORS = {
    "DQN": "#4472C4",
    "A3C": "#ED7D31",
    "PPO": "#70AD47",
    "HEFT": "#A5A5A5",
    "FFY": "#FFC000",
    "Reliable Offloading": "#5B9BD5",
    "Hybrid Greedy": "#C00000"
}

# =========================================================
# DATA EXTRACTION
# All values below are read from the uploaded CSV files.
# No reward values are manually hardcoded.
# =========================================================

def number(value):
    return pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]

def rl_value(metric, algorithm):
    if metric not in rl_df.index or algorithm not in rl_df.columns:
        return np.nan
    return number(rl_df.loc[metric, algorithm])

def baseline_value(column, algorithm):
    rows = baseline_df[
        baseline_df["algorithm"].str.casefold() == algorithm.casefold()
    ]
    if rows.empty or column not in baseline_df.columns:
        return np.nan
    return number(rows.iloc[0][column])

def controlled_value(column, policy="Hybrid Greedy"):
    rows = controlled_df[
        controlled_df["policy"].str.casefold() == policy.casefold()
    ]
    if rows.empty or column not in controlled_df.columns:
        return np.nan
    return number(rows.iloc[0][column])

def get_metric(metric):
    values = {}

    # RL algorithms: values come from rl_comparison.csv.
    rl_metric_map = {
        "reward": "reward",
        "reliability": "average_task_reliability",
        "delay": "average_delay",
        "energy": "average_energy",
        "success_rate": "success_rate"
    }

    # Baseline algorithms: values come from baseline_comparison(2).csv.
    baseline_metric_map = {
        "reward": "average_reward",
        "reliability": "average_task_reliability",
        "delay": "average_delay",
        "energy": "average_energy",
        "success_rate": "success_rate"
    }

    # Hybrid Greedy: values come from controlled_policy_comparison_with_hybrid.csv.
    controlled_metric_map = {
        "reward": "average_reward",
        "reliability": "average_reliability",
        "delay": "average_delay",
        "energy": "average_energy",
        "success_rate": "success_rate_percent"
    }

    for algorithm in ALGORITHMS:
        if algorithm in ["DQN", "A3C", "PPO"]:
            value = rl_value(rl_metric_map[metric], algorithm)

        elif algorithm in ["HEFT", "FFY", "Reliable Offloading"]:
            value = baseline_value(
                baseline_metric_map[metric], algorithm
            )

        else:
            value = controlled_value(controlled_metric_map[metric])

        # RL success rates are fractions (0.86), while baseline and
        # controlled CSVs store percentages (86.0). Convert all to %.
        if metric == "success_rate" and pd.notna(value) and value <= 1:
            value = value * 100

        values[algorithm] = value

    return values

# =========================================================
# GRAPH FUNCTION
# =========================================================

def make_graph(metric, title, ylabel, filename, decimals=4):
    values = get_metric(metric)

    valid = [
        algorithm for algorithm in ALGORITHMS
        if pd.notna(values[algorithm])
    ]

    if not valid:
        print(f"No data available for {metric}; graph skipped.")
        return

    y = [values[a] for a in valid]
    bar_colors = [COLORS[a] for a in valid]

    plt.figure(figsize=(12, 6))
    bars = plt.bar(
        valid, y,
        color=bar_colors,
        edgecolor="black",
        linewidth=0.8,
        width=0.65
    )

    plt.title(title, fontsize=15, fontweight="bold")
    plt.xlabel("Algorithms", fontsize=12)
    plt.ylabel(ylabel, fontsize=12)
    plt.xticks(rotation=20, ha="right")
    plt.grid(axis="y", linestyle="--", alpha=0.45)

    if metric == "reward":
        plt.axhline(0, color="black", linewidth=0.8)

    for bar, value in zip(bars, y):
        offset = 4 if value >= 0 else -15
        plt.annotate(
            f"{value:.{decimals}f}",
            (bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, offset),
            textcoords="offset points",
            ha="center",
            fontsize=8
        )

    plt.tight_layout()
    output_path = os.path.join(OUTPUT, filename)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print("Generated:", output_path)

    print(f"\n{metric.upper()} values:")
    for algorithm in valid:
        print(f"{algorithm}: {values[algorithm]}")

# =========================================================
# TASK-COUNT GRAPHS
# RL CSV does not contain local_tasks or mec_tasks.
# Therefore these graphs intentionally compare only the
# baseline and controlled-policy rows that contain task counts.
# =========================================================

def get_task_count_data():
    names = []
    local_counts = []
    mec_counts = []

    # Baseline rows: MEC count is the sum of the three MEC servers.
    for _, row in baseline_df.iterrows():
        name = str(row["algorithm"]).strip()
        if name not in ["HEFT", "FFY", "Reliable Offloading"]:
            continue

        local = number(row.get("local_tasks", np.nan))
        mec = sum(
            number(row.get(col, 0))
            for col in [
                "mec_server_1_tasks",
                "mec_server_2_tasks",
                "mec_server_3_tasks"
            ]
        )

        names.append(name)
        local_counts.append(local)
        mec_counts.append(mec)

    # Hybrid Greedy row from controlled-policy CSV.
    hybrid_rows = controlled_df[
        controlled_df["policy"].str.casefold() == "hybrid greedy"
    ]
    if not hybrid_rows.empty:
        row = hybrid_rows.iloc[0]
        names.append("Hybrid Greedy")
        local_counts.append(number(row["local_tasks"]))
        mec_counts.append(number(row["mec_tasks"]))

    return names, local_counts, mec_counts

def make_task_graph(which, title, ylabel, filename):
    names, local_counts, mec_counts = get_task_count_data()
    values = local_counts if which == "local" else mec_counts

    plt.figure(figsize=(10, 5))
    bars = plt.bar(
        names,
        values,
        color=[COLORS[n] for n in names],
        edgecolor="black",
        linewidth=0.8
    )

    plt.title(title, fontsize=15, fontweight="bold")
    plt.xlabel("Algorithms", fontsize=12)
    plt.ylabel(ylabel, fontsize=12)
    plt.xticks(rotation=20, ha="right")
    plt.grid(axis="y", linestyle="--", alpha=0.45)

    for bar, value in zip(bars, values):
        plt.annotate(
            f"{int(value)}",
            (bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=9
        )

    plt.tight_layout()
    output_path = os.path.join(OUTPUT, filename)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print("Generated:", output_path)

# =========================================================
# INVALID-ACTION GRAPH
# RL CSV does not contain invalid_actions, so only algorithms
# with recorded values are included.
# =========================================================

def make_invalid_actions_graph():
    names = []
    values = []

    for algorithm in ["HEFT", "FFY", "Reliable Offloading"]:
        value = baseline_value("invalid_actions", algorithm)
        if pd.notna(value):
            names.append(algorithm)
            values.append(value)

    value = controlled_value("invalid_actions")
    if pd.notna(value):
        names.append("Hybrid Greedy")
        values.append(value)

    plt.figure(figsize=(10, 5))
    bars = plt.bar(
        names,
        values,
        color=[COLORS[n] for n in names],
        edgecolor="black",
        linewidth=0.8
    )

    plt.title("Invalid Actions Comparison", fontsize=15, fontweight="bold")
    plt.xlabel("Algorithms", fontsize=12)
    plt.ylabel("Number of Invalid Actions", fontsize=12)
    plt.grid(axis="y", linestyle="--", alpha=0.45)

    for bar, value in zip(bars, values):
        plt.annotate(
            f"{int(value)}",
            (bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=9
        )

    plt.tight_layout()
    output_path = os.path.join(OUTPUT, "08_invalid_actions.png")
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print("Generated:", output_path)

# =========================================================
# GENERATE ALL GRAPHS
# =========================================================

make_graph(
    "reward",
    "Average Reward Comparison",
    "Average Reward",
    "01_reward.png",
    decimals=4
)

make_graph(
    "reliability",
    "Average Task Reliability Comparison",
    "Average Task Reliability",
    "02_reliability.png",
    decimals=4
)

make_graph(
    "delay",
    "Task Completion Delay Comparison",
    "Average Delay (seconds)",
    "03_delay.png",
    decimals=4
)

make_graph(
    "energy",
    "Energy Consumption Comparison",
    "Average Energy",
    "04_energy.png",
    decimals=6
)

make_graph(
    "success_rate",
    "Task Success Rate Comparison",
    "Success Rate (%)",
    "05_success_rate.png",
    decimals=2
)

make_task_graph(
    "local",
    "Local Task Execution Comparison",
    "Number of Local Tasks",
    "06_local_tasks.png"
)

make_task_graph(
    "mec",
    "MEC Task Offloading Comparison",
    "Number of MEC Tasks",
    "07_mec_tasks.png"
)

make_invalid_actions_graph()

print("\nAll available comparison graphs generated.")
print("Output folder:", OUTPUT)
print("\nNote: Task-count and invalid-action graphs exclude DQN, A3C and PPO")
print("because those metrics are not present in rl_comparison.csv.")
