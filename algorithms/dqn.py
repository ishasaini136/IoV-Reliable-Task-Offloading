
import os
from stable_baselines3 import DQN
from environment.offloading_env import IoVOffloadingEnv


def train_dqn(total_timesteps=200000):

    os.makedirs("models", exist_ok=True)

    env = IoVOffloadingEnv(
        w_r=0.5,
        w_t=0.25,
        w_e=0.25
    )

    try:
        model = DQN(
            policy="MlpPolicy",
            env=env,

            learning_rate=0.001,
            buffer_size=50000,
            learning_starts=1000,
            batch_size=32,
            gamma=0.99,

            train_freq=4,
            target_update_interval=1000,

            exploration_fraction=0.1,
            exploration_initial_eps=1.0,
            exploration_final_eps=0.05,

            verbose=1,
            seed=42
        )

        print("\n===== DQN SUMO TRAINING STARTED =====")
        print("Observation Space:", env.observation_space)
        print("Action Space:", env.action_space)
        print("Total Timesteps:", total_timesteps)

        model.learn(
            total_timesteps=total_timesteps,
            progress_bar=True
        )

        model.save("models/dqn_iov_sumo")

        print("\n===== DQN TRAINING COMPLETED =====")
        print("Model saved: models/dqn_iov_sumo.zip")

        return model

    finally:
        env.close()


if __name__ == "__main__":
    train_dqn(total_timesteps=200000)
