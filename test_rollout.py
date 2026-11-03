import torch

from environment.offloading_env import IoVOffloadingEnv
from algorithms.ppo.agent import PPOAgent
from algorithms.ppo.rollout_buffer import RolloutBuffer
from algorithms.ppo.gae import compute_gae


env = IoVOffloadingEnv(
    num_servers=3,
    w_r=0.5,
    w_t=0.25,
    w_e=0.25
)

agent = PPOAgent(state_dim=9, action_dim=4)
buffer = RolloutBuffer()

state, info = env.reset(seed=42)

done = False

while not done:

    action, log_prob, value = agent.select_action(state)

    next_state, reward, terminated, truncated, info = env.step(action)

    done = terminated or truncated

    buffer.add(
        agent.normalize_state(state).numpy(),
        action,
        reward,
        agent.normalize_state(next_state).numpy(),
        log_prob,
        value,
        terminated,
        truncated
    )

    state = next_state


# Calculate values of next states
import numpy as np

next_states = torch.tensor(
    np.array(buffer.next_states),
    dtype=torch.float32
)

with torch.no_grad():
    next_values = agent.critic(next_states).squeeze(-1).numpy()


# Calculate advantages and returns using GAE
advantages, returns = compute_gae(
    buffer.rewards,
    buffer.values,
    next_values.tolist(),
    buffer.terminateds,
    buffer.truncateds
)


# Print results
print("\n--- GAE Verification ---")

print("Experiences collected:", len(buffer.states))

print("Terminated:", sum(buffer.terminateds))
print("Truncated:", sum(buffer.truncateds))

print("Next values calculated:", len(next_values))
print("Advantages calculated:", len(advantages))
print("Returns calculated:", len(returns))

print("\nFirst 5 next values:", next_values[:5])
print("First 5 advantages:", advantages[:5])
print("First 5 returns:", returns[:5])

print("\nAll advantages finite:",
      all(torch.isfinite(torch.tensor(advantages))))

print("All returns finite:",
      all(torch.isfinite(torch.tensor(returns))))

env.close()