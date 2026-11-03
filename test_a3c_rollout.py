
import torch

from algorithms.a3c import ActorCritic
from environment.offloading_env import IoVOffloadingEnv


# ==========================================
# STEP 1: Create Environment
# ==========================================

env = IoVOffloadingEnv(
    num_servers=3,
    w_r=0.5,
    w_t=0.25,
    w_e=0.25
)


# ==========================================
# STEP 2: Create Actor-Critic Model
# ==========================================

model = ActorCritic(state_dim=9, action_dim=4)


# ==========================================
# STEP 3: Reset Environment
# ==========================================

state, info = env.reset(seed=42)


# ==========================================
# STEP 4: Initialize Experience Lists
# ==========================================

states = []
actions = []
rewards = []
log_probs = []
values = []
entropies = []


# ==========================================
# STEP 5: Collect Experiences (Rollout)
# ==========================================

for step in range(5):

    # Convert state to tensor
    state_tensor = torch.tensor(state, dtype=torch.float32)

    # Forward pass
    action_logits, state_value = model(state_tensor)

    # Create action distribution
    distribution = torch.distributions.Categorical(
        logits=action_logits
    )

    # Select action
    action = distribution.sample()

    # Store experience
    states.append(state_tensor)
    actions.append(action.item())
    log_probs.append(distribution.log_prob(action))
    values.append(state_value.squeeze())
    entropies.append(distribution.entropy())

    # Execute action in environment
    next_state, reward, terminated, truncated, info = env.step(
        action.item()
    )

    rewards.append(reward)

    state = next_state

    # Stop if episode ends
    if terminated or truncated:
        break


# ==========================================
# STEP 6: Calculate n-step Returns
# ==========================================

gamma = 0.99

if terminated:
    R = 0.0

else:
    next_state_tensor = torch.tensor(
        next_state, dtype=torch.float32
    )

    with torch.no_grad():
        _, next_value = model(next_state_tensor)

    R = next_value.item()


returns = []

for reward in reversed(rewards):

    R = reward + gamma * R

    returns.insert(0, R)


# ==========================================
# STEP 7: Calculate Advantages
# ==========================================

returns_tensor = torch.tensor(
    returns, dtype=torch.float32
)

values_tensor = torch.stack(values)

advantages = returns_tensor - values_tensor


# ==========================================
# STEP 8: Calculate Actor Loss
# ==========================================

log_probs_tensor = torch.stack(log_probs)

actor_loss = -(
    log_probs_tensor * advantages.detach()
).mean()


# ==========================================
# STEP 9: Calculate Critic Loss
# ==========================================

critic_loss = 0.5 * advantages.pow(2).mean()


# ==========================================
# STEP 10: Calculate Entropy
# ==========================================

entropy_tensor = torch.stack(entropies)

entropy = entropy_tensor.mean()


# ==========================================
# STEP 11: Calculate Total Loss
# ==========================================

value_coef = 0.5
entropy_coef = 0.01

total_loss = (
    actor_loss
    + value_coef * critic_loss
    - entropy_coef * entropy
)


# ==========================================
# STEP 12: Update Actor-Critic Network
# ==========================================

import torch.optim as optim

# Create optimizer
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Save old weights for testing
old_weight = model.fc1.weight.detach().clone()

# Clear previous gradients
optimizer.zero_grad()

# Calculate gradients
total_loss.backward()

# Update network weights
optimizer.step()

# Check whether weights changed
new_weight = model.fc1.weight.detach()

print("\n========== NETWORK UPDATE ==========")
print("Weights Updated:", not torch.equal(old_weight, new_weight))

# ==========================================
# STEP 12: Print Results
# ==========================================

print("\n========== ROLLOUT RESULTS ==========")

print("Collected Experiences:", len(states))
print("Actions:", actions)
print("Rewards:", rewards)

print("\n========== RETURN AND ADVANTAGE ==========")

print("Discounted Returns:", returns)
print("Predicted Values:", values_tensor.detach().numpy())
print("Advantages:", advantages.detach().numpy())

print("\n========== LOSS RESULTS ==========")

print("Actor Loss:", actor_loss.item())
print("Critic Loss:", critic_loss.item())
print("Entropy:", entropy.item())
print("Total Loss:", total_loss.item())
