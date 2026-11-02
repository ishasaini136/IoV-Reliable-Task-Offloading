
# ============================================================
# IoV RELIABLE TASK OFFLOADING
# Synthetic Task Generator
# ============================================================

import random
import csv
import os


def generate_tasks(
    num_tasks=1000,
    seed=42,
    min_data_size=0.5,
    max_data_size=10.0,
    min_cpu_cycles=0.5e9,
    max_cpu_cycles=2e9,
    min_deadline=0.5,
    max_deadline=5.0,
    min_vulnerability=0.01,
    max_vulnerability=0.20
):
    """
    Generate synthetic computational tasks for IoV vehicles.

    Task model:
        H_i = {D_i, C_i, T_i_max, V_i}

    Returns:
        A list containing task dictionaries.

    Units:
        Data size       : bits
        CPU cycles      : cycles
        Deadline        : seconds
        Vulnerability   : dimensionless
    """

    if num_tasks <= 0:
        raise ValueError("Number of tasks must be positive.")

    random.seed(seed)

    tasks = []

    for i in range(num_tasks):

        # Generate task parameters
        data_size_mb = random.uniform(
            min_data_size, max_data_size
        )

        cpu_cycles = random.uniform(
            min_cpu_cycles, max_cpu_cycles
        )

        deadline = random.uniform(
            min_deadline, max_deadline
        )

        vulnerability = random.uniform(
            min_vulnerability, max_vulnerability
        )

        # Convert MB to bits
        data_size_bits = data_size_mb * 8 * 1024 * 1024

        task = {
            "task_id": i + 1,
            "data_size_bits": data_size_bits,
            "cpu_cycles": cpu_cycles,
            "deadline": deadline,
            "vulnerability": vulnerability
        }

        tasks.append(task)

    return tasks


def save_tasks_to_csv(tasks, filename="data/tasks.csv"):
    """
    Save generated tasks into a CSV file.
    """

    if not tasks:
        raise ValueError("Cannot save an empty task list.")

    os.makedirs(os.path.dirname(filename) or ".", exist_ok=True)

    with open(filename, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=tasks[0].keys()
        )

        writer.writeheader()
        writer.writerows(tasks)

    print(f"Successfully saved {len(tasks)} tasks to {filename}")


if __name__ == "__main__":

    # Generate 1000 synthetic tasks
    tasks = generate_tasks(
        num_tasks=1000,
        seed=42
    )

    # Save tasks
    save_tasks_to_csv(tasks)

    # Display sample tasks
    print("\nFirst 5 generated tasks:\n")

    for task in tasks[:5]:
        print(task)
