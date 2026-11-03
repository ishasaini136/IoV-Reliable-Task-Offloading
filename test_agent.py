from environment.offloading_env import IoVOffloadingEnv
from algorithms.ppo.agent import PPOAgent

# Create environment
env = IoVOffloadingEnv(
    num_servers=3,
    w_r=0.5,
    w_t=0.25,
    w_e=0.25
)

# Create PPO agent
agent = PPOAgent(
    state_dim=9,
    action_dim=4
)

# Reset environment
state, info = env.reset(seed=42)

# Agent selects an action
action, log_prob, value = agent.select_action(state)

# Execute action
next_state, reward, terminated, truncated, info = env.step(action)

print("Selected Action:", action)
print("Log Probability:", log_prob)
print("State Value:", value)
print("Reward:", reward)
print("Next State:", next_state)
print("Task Information:", info)

env.close()