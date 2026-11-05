from stable_baselines3 import DQN

model = DQN.load("models/dqn_iov.zip")

print("DQN Model Loaded Successfully!")