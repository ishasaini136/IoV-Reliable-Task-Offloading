import os
import pandas as pd
import matplotlib.pyplot as plt

# Read mobility data
input_file = "simulation/results/vehicle_mobility.csv"

# Folder to save graphs
output_dir = "simulation/results/mobility_graphs"
os.makedirs(output_dir, exist_ok=True)

df = pd.read_csv(input_file)

# Professional graph settings
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "lines.linewidth": 1.5,
    "figure.figsize": (8, 5)
})


# 1. Average Vehicle Speed vs Simulation Time

speed = df.groupby("time")["speed"].mean()

plt.figure()
plt.plot(speed.index, speed.values)
plt.xlabel("Simulation Time (s)")
plt.ylabel("Average Vehicle Speed (m/s)")
plt.title("Average Vehicle Speed vs Simulation Time")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()

plt.savefig(
    os.path.join(output_dir, "average_speed_vs_time.png"),
    dpi=300
)
plt.close()


# 2. Vehicle Trajectories

plt.figure(figsize=(8, 6))

vehicle_ids = df["vehicle_id"].drop_duplicates().head(10)

for vehicle_id in vehicle_ids:
    vehicle = df[df["vehicle_id"] == vehicle_id].sort_values("time")

    plt.plot(
        vehicle["x"],
        vehicle["y"],
        label=f"Vehicle {vehicle_id}"
    )

plt.xlabel("X Position (m)")
plt.ylabel("Y Position (m)")
plt.title("Vehicle Movement Trajectories")
plt.legend(fontsize=8)
plt.grid(True, linestyle="--", alpha=0.5)
plt.axis("equal")
plt.tight_layout()

plt.savefig(
    os.path.join(output_dir, "vehicle_trajectories.png"),
    dpi=300
)
plt.close()


# 3. Active Vehicles vs Simulation Time

active_vehicles = df.groupby("time")["vehicle_id"].nunique()

plt.figure()
plt.plot(active_vehicles.index, active_vehicles.values)
plt.xlabel("Simulation Time (s)")
plt.ylabel("Number of Active Vehicles")
plt.title("Active Vehicles vs Simulation Time")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()

plt.savefig(
    os.path.join(output_dir, "active_vehicles_vs_time.png"),
    dpi=300
)
plt.close()


print("All line graphs generated successfully!")
print("Saved in:", output_dir)
print("Total records:", len(df))
print("Unique vehicles:", df["vehicle_id"].nunique())