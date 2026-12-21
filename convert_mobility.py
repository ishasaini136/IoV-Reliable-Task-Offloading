import re
import csv

input_file = "simulation/results/sumo_output.txt"
output_file = "simulation/results/vehicle_mobility.csv"

data = []
current_step = None

with open(input_file, "r") as file:

    for line in file:

        step_match = re.search(r"Simulation Step:\s*(\d+)", line)

        if step_match:
            current_step = int(step_match.group(1))
            continue

        match = re.match(
            r"\s*(\d+)\s+\(([-\d.]+),\s*([-\d.]+)\)\s+([-\d.]+)\s+(\S+)",
            line
        )

        if match and current_step is not None:

            vehicle_id, x, y, speed, edge = match.groups()

            data.append([
                current_step,
                vehicle_id,
                float(x),
                float(y),
                float(speed),
                edge
            ])

with open(output_file, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "time", "vehicle_id", "x", "y", "speed", "edge_id"
    ])

    writer.writerows(data)

print("Mobility data converted successfully!")
print("Total records:", len(data))
print("Saved at:", output_file)