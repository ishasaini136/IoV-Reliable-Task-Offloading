import torch
import numpy as np

from environment.offloading_env import IoVOffloadingEnv
from algorithms.ppo.agent import PPOAgent
from algorithms.ppo.rollout_buffer import RolloutBuffer
from algorithms.ppo.gae import compute_gae


# Create environment
env = IoVOffloadingEnv(
    num_servers=3,
    w_r=0.5,
    w_t=0.25,
    w_e=0.25
)

# Create PPO agent
agent = PPOAgent(state_dim=9, action_dim=4)

# Create buffer
buffer = RolloutBuffer()

# Reset environment
state, info = env.reset(seed=42)

done = False

# Collect experiences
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


# Calculate next state values
next_states = torch.tensor(
    np.array(buffer.next_states),
    dtype=torch.float32
)

with torch.no_grad():
    next_values = agent.critic(next_states).squeeze(-1).numpy()


# Calculate GAE
advantages, returns = compute_gae(
    buffer.rewards,
    buffer.values,
    next_values.tolist(),
    buffer.terminateds,
    buffer.truncateds,
    gamma=1.0
)


# Store original network parameters
actor_before = [
    p.detach().clone()
    for p in agent.actor.parameters()
]

critic_before = [
    p.detach().clone()
    for p in agent.critic.parameters()
]


# Perform PPO update
losses = agent.update(
    buffer,
    advantages,
    returns
)


# Check parameter changes
actor_changed = any(
    not torch.equal(old, new)
    for old, new in zip(actor_before, agent.actor.parameters())
)

critic_changed = any(
    not torch.equal(old, new)
    for old, new in zip(critic_before, agent.critic.parameters())
)


print("\n------ PPO UPDATE TEST ------")

print("Experiences:", len(buffer.states))

print("Actor loss:", losses["actor_loss"])
print("Critic loss:", losses["critic_loss"])

print("Actor parameters updated:", actor_changed)
print("Critic parameters updated:", critic_changed)

print(
    "Losses finite:",
    np.isfinite(losses["actor_loss"])
    and np.isfinite(losses["critic_loss"])
)

env.close()