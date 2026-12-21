import os
import pandas as pd

from environment.offloading_env import IoVOffloadingEnv

from algorithms.baselines import (
    run_greedy_episode,
    run_heft_episode,
    run_ffy_episode,
    run_reliable_episode
)


def main():

    os.makedirs("results", exist_ok=True)

    algorithms = [
        ("Greedy", run_greedy_episode),
        ("HEFT", run_heft_episode),
        ("FFY", run_ffy_episode),
        ("Reliable Offloading", run_reliable_episode)
    ]

    all_results = []

    print("\nStarting SUMO-based baseline evaluation...\n")

    for name, evaluation_function in algorithms:

        print(f"\nEvaluating {name}...")

        env = IoVOffloadingEnv(
            dataset_path="data/tasks.csv",
            mobility_path="simulation/results/vehicle_mobility.csv",
            num_servers=3,
            communication_range=3000.0,
            w_r=0.5,
            w_t=0.25,
            w_e=0.25
        )

        try:
            result = evaluation_function(env)
            all_results.append(result)

            print(
                f"{name}: "
                f"Reward = {result['average_reward']:.6f}, "
                f"Reliability = {result['average_task_reliability']:.6f}, "
                f"Delay = {result['average_delay']:.6f}, "
                f"Energy = {result['average_energy']:.6f}, "
                f"Success Rate = {result['success_rate']:.2f}%"
            )

        finally:
            env.close()

    results_df = pd.DataFrame(all_results)

    output_path = "results/baseline_comparison.csv"

    results_df.to_csv(output_path, index=False)

    print("\n==========================================")
    print("BASELINE EVALUATION COMPLETED")
    print("==========================================")

    print(results_df.to_string(index=False))

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()