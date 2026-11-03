from environment.offloading_env import IoVOffloadingEnv

# Create environment with 3 MEC servers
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

# Test offloading to MEC Server 3
next_state, reward, terminated, truncated, info = env.step(3)

print("\nNext State:", next_state)
print("Reward:", reward)
print("Task Information:", info)
print("Episode Terminated:", terminated)

# Reset environment
env.reset(seed=42)

# Test sequential CPU allocation on MEC Server 1
print("\nSequential CPU Allocation Test")

for i in range(5):

    if env.current_step >= env.max_steps:
        break

    next_state, reward, terminated, truncated, info = env.step(1)

    print(
        f"Task {i + 1}: "
        f"Remaining Server 1 CPU = "
        f"{env.server_capacities[0]:.2e}, "
        f"Reward = {reward:.6f}"
    )