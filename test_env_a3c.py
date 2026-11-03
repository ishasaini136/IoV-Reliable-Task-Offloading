from environment.offloading_env import IoVOffloadingEnv

# Create IoV environment
env = IoVOffloadingEnv(
    num_servers=3,
    w_r=0.5,
    w_t=0.25,
    w_e=0.25
)

# Reset environment
state, info = env.reset(seed=42)

print("Initial State:", state)
print("State Shape:", state.shape)

print("Action Space:", env.action_space)

# Select MEC Server 3
action = 3

# Perform action
next_state, reward, terminated, truncated, info = env.step(action)

print("\nSelected Action:", action)
print("Next State:", next_state)
print("Next State Shape:", next_state.shape)
print("Reward:", reward)
print("Terminated:", terminated)
print("Truncated:", truncated)
print("Task Information:", info)