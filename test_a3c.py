
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


# ==========================================================
# ACTOR-CRITIC NETWORK FOR IoV TASK OFFLOADING
# ==========================================================

class ActorCritic(nn.Module):

    def __init__(self, state_dim, action_dim):

        super(ActorCritic, self).__init__()

        # Shared layers
        self.fc1 = nn.Linear(state_dim, 128)
        self.fc2 = nn.Linear(128, 128)

        # Actor network
        self.actor = nn.Linear(128, action_dim)

        # Critic network
        self.critic = nn.Linear(128, 1)

    def forward(self, state):

        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))

        action_logits = self.actor(x)
        state_value = self.critic(x)

        return action_logits, state_value

    def select_action(self, state):

        with torch.no_grad():

            action_logits, _ = self.forward(state)

            distribution = torch.distributions.Categorical(
                logits=action_logits
            )

            action = distribution.sample()

        return action.item()


# ==========================================================
# TEST ACTOR-CRITIC NETWORK
# ==========================================================

if __name__ == "__main__":

    state_dim = 18
    action_dim = 4

    model = ActorCritic(state_dim, action_dim)

    state = torch.rand(state_dim)

    action_logits, state_value = model(state)

    probabilities = F.softmax(action_logits, dim=-1)

    print("Action probabilities:", probabilities)
    print("Sum of probabilities:", probabilities.sum().item())

    distribution = torch.distributions.Categorical(
        logits=action_logits
    )

    action = distribution.sample()

    log_probability = distribution.log_prob(action)

    print("Sampled action:", action.item())
    print("Log probability:", log_probability.item())

    # A3C loss calculation test

    target_return = torch.tensor([8.75])

    advantage = target_return - state_value

    actor_loss = -log_probability * advantage.detach()

    critic_loss = 0.5 * advantage.pow(2).mean()

    entropy = distribution.entropy()

    value_coef = 0.5
    entropy_coef = 0.01

    total_loss = (
        actor_loss
        + value_coef * critic_loss
        - entropy_coef * entropy
    )

    print("Target Return:", target_return.item())
    print("Advantage:", advantage.item())
    print("Actor Loss:", actor_loss.item())
    print("Critic Loss:", critic_loss.item())
    print("Entropy:", entropy.item())
    print("Total Loss:", total_loss.item())

    # Update network weights

    optimizer = optim.Adam(
        model.parameters(),
        lr=0.001
    )

    old_weight = model.fc1.weight.detach().clone()

    optimizer.zero_grad()

    total_loss.backward()

    optimizer.step()

    new_weight = model.fc1.weight.detach()

    print(
        "Weights updated:",
        not torch.equal(old_weight, new_weight)
    )

    print("Action logits:", action_logits)
    print("Action logits shape:", action_logits.shape)

    print("State value:", state_value)
    print("State value shape:", state_value.shape)

    action = model.select_action(state)

    print("Selected action:", action)

    # Discounted returns function

    def calculate_returns(rewards, gamma):

        returns = []
        G = 0

        for reward in reversed(rewards):

            G = reward + gamma * G
            returns.insert(0, G)

        return returns

    rewards = [2, 3, 5]
    gamma = 0.9

    returns = calculate_returns(rewards, gamma)

    print("Rewards:", rewards)
    print("Discounted Returns:", returns)