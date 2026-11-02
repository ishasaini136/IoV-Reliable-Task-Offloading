from stable_baselines3 import DQN

from environment.offloading_env import IoVOffloadingEnv


def train_dqn(total_timesteps=10000):
    """
    Train a DQN agent for the IoV task-offloading environment.
    """

    # Create the IoV environment
    env = IoVOffloadingEnv()

    # Create the DQN agent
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
        verbose=1
    )

    # Train the agent
    model.learn(total_timesteps=total_timesteps)

    # Save the trained model
    model.save("models/dqn_iov")

    print("DQN training completed successfully.")

    return model


if __name__ == "__main__":
    train_dqn(total_timesteps=10000)