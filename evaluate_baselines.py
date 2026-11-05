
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

    # Create the common environment
    env = IoVOffloadingEnv(
        dataset_path="data/tasks.csv",
        num_servers=3,
        w_r=0.4,
        w_t=0.3,
        w_e=0.3
    )

    algorithms = [
        ("Greedy", run_greedy_episode),
        ("HEFT", run_heft_episode),
        ("FFY", run_ffy_episode),
        ("Reliable Offloading", run_reliable_episode)
    ]

    all_results = []

    print("\nStarting baseline evaluation...\n")

    for name, evaluation_function in algorithms:

        print(f"Evaluating {name}...")

        result = evaluation_function(env)

        all_results.append(result)

        print(
            f"{name}: "
            f"Reward = {result['average_reward']:.4f}, "
            f"Reliability = {result['average_task_reliability']:.4f}, "
            f"Delay = {result['average_delay']:.6f}, "
            f"Energy = {result['average_energy']:.6f}, "
            f"Success Rate = {result['success_rate']:.2f}%"
        )

    # Save results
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
