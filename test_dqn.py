
import os
import numpy as np
import pandas as pd
from stable_baselines3 import DQN
from environment.offloading_env import IoVOffloadingEnv


def test_dqn(number_of_episodes=200):

    os.makedirs("results", exist_ok=True)

    env = IoVOffloadingEnv()

    try:
        # Load already trained model
        model = DQN.load("models/dqn_iov.zip", env=env)

        all_episode_results = []

        print("\n===== DQN EVALUATION STARTED =====")

        for episode in range(1, number_of_episodes + 1):

            obs, info = env.reset()

            total_reward = 0.0
            delays = []
            energies = []
            reliabilities = []

            success_count = 0
            step = 0
            done = False

            while not done:

                action, _states = model.predict(
                    obs, deterministic=True
                )

                action = int(action)

                obs, reward, terminated, truncated, info = env.step(action)

                total_reward += float(reward)

                delays.append(info["delay"])
                energies.append(info["energy"])
                reliabilities.append(info["reliability"])

                if info["success"]:
                    success_count += 1

                step += 1
                done = terminated or truncated

            # Calculate episode metrics
            average_reliability = np.mean(reliabilities)
            minimum_reliability = np.min(reliabilities)
            maximum_reliability = np.max(reliabilities)

            average_delay = np.mean(delays)
            average_energy = np.mean(energies)
            total_energy = np.sum(energies)

            success_rate = (success_count / step) * 100 if step else 0

            # DQN is not an actor-critic algorithm
            actor_loss = np.nan
            critic_loss = np.nan

            episode_result = {
                "episode": episode,
                "reward": total_reward,
                "average_task_reliability": average_reliability,
                "minimum_reliability": minimum_reliability,
                "maximum_reliability": maximum_reliability,
                "average_delay": average_delay,
                "average_energy": average_energy,
                "total_energy": total_energy,
                "success_rate": success_rate,
                "actor_loss": actor_loss,
                "critic_loss": critic_loss
            }

            all_episode_results.append(episode_result)

            print(f"\nEpisode: {episode}")
            print(f"Reward: {total_reward:.4f}")
            print(f"Average Reliability: {average_reliability:.4f}")
            print(f"Minimum Reliability: {minimum_reliability:.4f}")
            print(f"Maximum Reliability: {maximum_reliability:.4f}")
            print(f"Average Delay: {average_delay:.4f}")
            print(f"Average Energy: {average_energy:.4f}")
            print(f"Total Energy: {total_energy:.4f}")
            print(f"Success Rate: {success_rate:.2f}%")

        # Save all episode results
        df = pd.DataFrame(all_episode_results)

        df.to_csv(
            "results/dqn_results.csv",
            index=False
        )

        print("\n===== DQN EVALUATION COMPLETED =====")
        print("Results saved: results/dqn_results.csv")

        print("\n===== DQN RESULTS TABLE =====")
        print(df.to_string(index=False))

    finally:
        env.close()


if __name__ == "__main__":
    test_dqn(number_of_episodes=200)
