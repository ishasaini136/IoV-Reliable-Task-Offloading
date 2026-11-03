
import torch
import torch.optim as optim

from algorithms.a3c import ActorCritic
from environment.offloading_env import IoVOffloadingEnv


def train_worker(global_model, optimizer, worker_id):

    # STEP 1: Create local network
    local_model = ActorCritic(state_dim=9, action_dim=4)

    # Synchronize local network with global network
    local_model.load_state_dict(global_model.state_dict())

    # STEP 2: Create IoV environment
    env = IoVOffloadingEnv(
        num_servers=3,
        w_r=0.5,
        w_t=0.25,
        w_e=0.25
    )

    state, info = env.reset(seed=42 + worker_id)

    # STEP 3: Initialize experience lists
    log_probs = []
    values = []
    rewards = []
    entropies = []

    gamma = 0.99
    rollout_steps = 5

    terminated = False
    truncated = False

    # STEP 4: Collect real experiences
    for step in range(rollout_steps):

        state_tensor = torch.tensor(
            state, dtype=torch.float32
        )

        # Local network prediction
        action_logits, state_value = local_model(state_tensor)

        # Select action
        distribution = torch.distributions.Categorical(
            logits=action_logits
        )

        action = distribution.sample()

        log_prob = distribution.log_prob(action)
        entropy = distribution.entropy()

        # Store experience
        log_probs.append(log_prob)
        values.append(state_value.squeeze())
        entropies.append(entropy)

        # Interact with IoV environment
        next_state, reward, terminated, truncated, info = env.step(
            action.item()
        )

        rewards.append(reward)
        state = next_state

        if terminated or truncated:
            break

    # STEP 5: Calculate bootstrap value
    if terminated:
        R = 0.0
    else:
        next_state_tensor = torch.tensor(
            state, dtype=torch.float32
        )

        with torch.no_grad():
            _, next_value = local_model(next_state_tensor)

        R = next_value.item()

    # STEP 6: Calculate n-step returns
    returns = []

    for reward in reversed(rewards):
        R = reward + gamma * R
        returns.insert(0, R)

    returns_tensor = torch.tensor(
        returns, dtype=torch.float32
    )

    # STEP 7: Calculate advantages
    values_tensor = torch.stack(values)

    advantages = returns_tensor - values_tensor

    # STEP 8: Calculate Actor loss
    log_probs_tensor = torch.stack(log_probs)

    actor_loss = -(
        log_probs_tensor * advantages.detach()
    ).mean()

    # STEP 9: Calculate Critic loss
    critic_loss = 0.5 * advantages.pow(2).mean()

    # STEP 10: Calculate entropy
    entropy_tensor = torch.stack(entropies)

    entropy = entropy_tensor.mean()

    # STEP 11: Calculate total loss
    total_loss = (
        actor_loss
        + 0.5 * critic_loss
        - 0.01 * entropy
    )

    # STEP 12: Calculate local gradients
    local_model.zero_grad()

    total_loss.backward()

    # STEP 13: Transfer gradients to global network
    optimizer.zero_grad()

    for global_param, local_param in zip(
        global_model.parameters(),
        local_model.parameters()
    ):

        if local_param.grad is not None:
            global_param.grad = local_param.grad.detach().clone()

    # STEP 14: Update global network
    optimizer.step()

    # STEP 15: Synchronize local network
    local_model.load_state_dict(global_model.state_dict())

    # STEP 16: Display results
    print("\nWorker:", worker_id)
    print("Experiences collected:", len(rewards))
    print("Rewards:", rewards)
    print("Returns:", returns)
    print("Actor Loss:", actor_loss.item())
    print("Critic Loss:", critic_loss.item())
    print("Total Loss:", total_loss.item())
    print("Global network updated: True")


def main():

    # Create global network
    global_model = ActorCritic(
        state_dim=9,
        action_dim=4
    )

    # Create global optimizer
    optimizer = optim.Adam(
        global_model.parameters(),
        lr=0.001
    )

    # Run one worker
    train_worker(
        global_model,
        optimizer,
        worker_id=0
    )

    print("\nWorker execution completed.")


if __name__ == "__main__":
    main()
