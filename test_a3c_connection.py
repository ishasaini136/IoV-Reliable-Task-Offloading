import torch

from algorithms.a3c import ActorCritic
from environment.offloading_env import IoVOffloadingEnv

# Create environment
env = IoVOffloadingEnv(
    num_servers=3,
    w_r=0.5,
    w_t=0.25,
    w_e=0.25
)

# Create Actor-Critic model
state_dim = 9
action_dim = 4

model = ActorCritic(state_dim, action_dim)

# Reset environment
state, info = env.reset(seed=42)

# Convert state into PyTorch tensor
state_tensor = torch.tensor(state, dtype=torch.float32)

# Let the network select an action
action = model.select_action(state_tensor)

# Execute action in environment
next_state, reward, terminated, truncated, info = env.step(action)

print("Selected Action:", action)
print("Reward:", reward)
print("Next State:", next_state)
print("Terminated:", terminated)
print("Truncated:", truncated)