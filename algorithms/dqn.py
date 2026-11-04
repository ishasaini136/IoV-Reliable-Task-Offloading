
import os
from stable_baselines3 import DQN
from environment.offloading_env import IoVOffloadingEnv


def train_dqn(total_timesteps=10000):
    """
    Train a DQN agent for IoV reliable task offloading.
    """

    # Create models directory
    os.makedirs("models", exist_ok=True)

    # Create IoV environment
    env = IoVOffloadingEnv()

    try:
        # Initialize DQN model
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

        print("\n===== DQN TRAINING STARTED =====")
        print("Total Timesteps:", total_timesteps)

        # Train the model
        model.learn(
            total_timesteps=total_timesteps,
            progress_bar=True
        )

        # Save trained model
        model.save("models/dqn_iov")

        print("\n===== TRAINING COMPLETED =====")
        print("Model saved at: models/dqn_iov")

        return model

    finally:
        env.close()


if __name__ == "__main__":
    train_dqn(total_timesteps=10000)
