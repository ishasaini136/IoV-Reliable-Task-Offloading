
import os
import numpy as np
import pandas as pd
from stable_baselines3 import DQN
from environment.offloading_env import IoVOffloadingEnv


def test_dqn(number_of_episodes=200):

    os.makedirs("results", exist_ok=True)

    env = IoVOffloadingEnv(
        w_r=0.5,
        w_t=0.25,
        w_e=0.25
    )

    try:
        model = DQN.load(
            "models/dqn_iov_sumo.zip",
            env=env
        )

        all_episode_results = []

        print("\n===== DQN SUMO EVALUATION STARTED =====")

        for episode in range(1, number_of_episodes + 1):

            obs, info = env.reset()

            total_reward = 0.0
            delays = []
            energies = []
            reliabilities = []

            success_count = 0
            invalid_count = 0
            local_count = 0
            mec_count = 0

            done = False

            while not done:

                action, _ = model.predict(
                    obs,
                    deterministic=True
                )

                action = int(action)

                obs, reward, terminated, truncated, info = env.step(action)

                total_reward += float(reward)

                delays.append(info["delay"])
                energies.append(info["energy"])
                reliabilities.append(info["reliability"])

                if info["success"]:
                    success_count += 1

                if info["invalid_action"]:
                    invalid_count += 1
                elif action == 0:
                    local_count += 1
                else:
                    mec_count += 1

                done = terminated or truncated

            steps = len(delays)

            result = {
                "episode": episode,
                "reward": total_reward,
                "average_task_reliability": np.mean(reliabilities),
                "minimum_reliability": np.min(reliabilities),
                "maximum_reliability": np.max(reliabilities),
                "average_delay": np.mean(delays),
                "average_energy": np.mean(energies),
                "total_energy": np.sum(energies),
                "success_rate": (success_count / steps) * 100,
                "local_tasks": local_count,
                "mec_tasks": mec_count,
                "invalid_actions": invalid_count
            }

            all_episode_results.append(result)

            print(
                f"Episode {episode}/{number_of_episodes} | "
                f"Reward: {total_reward:.4f} | "
                f"Reliability: {result['average_task_reliability']:.6f} | "
                f"Delay: {result['average_delay']:.4f} | "
                f"Energy: {result['average_energy']:.6f} | "
                f"Success: {result['success_rate']:.2f}% | "
                f"Invalid: {invalid_count}"
            )

        df = pd.DataFrame(all_episode_results)

        df.to_csv(
            "results/dqn_results_sumo.csv",
            index=False
        )

        print("\n===== DQN EVALUATION COMPLETED =====")
        print("Saved: results/dqn_results_sumo.csv")
        print("\nAverage Results:")
        print(df.mean(numeric_only=True))

    finally:
        env.close()


if __name__ == "__main__":
    test_dqn(number_of_episodes=200)
