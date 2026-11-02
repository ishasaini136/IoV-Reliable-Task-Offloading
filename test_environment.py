
from environment.offloading_env import IoVOffloadingEnv

# Create the environment with 3 MEC servers
env = IoVOffloadingEnv(num_servers=3)

# Reset the environment
state, info = env.reset(seed=42)

print("Initial State:", state)
print("State Shape:", state.shape)
print("Action Space:", env.action_space)

# Try action 1: Offload to MEC server 1
next_state, reward, terminated, truncated, info = env.step(3)

print("\nNext State:", next_state)
print("Reward:", reward)
print("Task Information:", info)
print("Episode Terminated:", terminated)

# Test sequential allocation on MEC Server 1

env.reset(seed=42)

print("\nSequential CPU Allocation Test")

for i in range(5):
    env.step(1)

    print(
        f"Task {i + 1}: "
        f"Remaining Server 1 CPU = "
        f"{env.server_capacities[0]:.2e}"
    )