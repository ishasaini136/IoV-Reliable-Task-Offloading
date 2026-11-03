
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

        # -------------------------------
        # 1. Shared Neural Network Layers
        # -------------------------------

        self.fc1 = nn.Linear(state_dim, 128)
        self.fc2 = nn.Linear(128, 128)

        # -------------------------------
        # 2. Actor Network
        # -------------------------------
        # Produces action scores (logits)

        self.actor = nn.Linear(128, action_dim)

        # -------------------------------
        # 3. Critic Network
        # -------------------------------
        # Estimates the value of the state

        self.critic = nn.Linear(128, 1)

    # ======================================================
    # FORWARD PASS
    # ======================================================

    def forward(self, state):

        # Shared layers
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))

        # Actor output
        action_logits = self.actor(x)

        # Critic output
        state_value = self.critic(x)

        return action_logits, state_value

    # ======================================================
    # SELECT ACTION
    # ======================================================

    def select_action(self, state):

        with torch.no_grad():

            # Get actor output
            action_logits, _ = self.forward(state)

            # Convert logits into probabilities
            probabilities = F.softmax(action_logits, dim=-1)

            # Create probability distribution
            distribution = torch.distributions.Categorical(
                probabilities
            )

            # Sample an action
            action = distribution.sample()

        return action.item()


# ==========================================================
# END OF ACTOR-CRITIC NETWORK
# ==========================================================
# ==========================================================
# TEST ACTOR-CRITIC NETWORK
# ==========================================================

state_dim = 9
action_dim = 4

# Create the network
model = ActorCritic(state_dim, action_dim)

# Create a sample state
state = torch.rand(state_dim)

# Forward pass
action_logits, state_value = model(state)

# Convert logits into probabilities
probabilities = F.softmax(action_logits, dim=-1)

print("Action probabilities:", probabilities)
print("Sum of probabilities:", probabilities.sum().item())

distribution = torch.distributions.Categorical(probabilities)

action = distribution.sample()

log_probability = distribution.log_prob(action)

print("Sampled action:", action.item())
print("Log probability:", log_probability.item())

# ==========================================
# A3C LOSS CALCULATION TEST
# ==========================================

# Sample target return for testing
target_return = torch.tensor([8.75])

# Calculate advantage
advantage = target_return - state_value

# Actor loss
actor_loss = -log_probability * advantage.detach()

# Critic loss
critic_loss = 0.5 * advantage.pow(2).mean()

# Entropy
entropy = distribution.entropy()

# Coefficients
value_coef = 0.5
entropy_coef = 0.01

# Total loss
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

# ==========================================
# UPDATE NETWORK WEIGHTS
# ==========================================

# Create optimizer
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Store old weights
old_weight = model.fc1.weight.detach().clone()

# Clear previous gradients
optimizer.zero_grad()

# Calculate gradients
total_loss.backward()

# Update weights
optimizer.step()

# Store new weights
new_weight = model.fc1.weight.detach()

# Check whether weights changed
print("Weights updated:", not torch.equal(old_weight, new_weight))

# Print outputs
print("Action logits:", action_logits)
print("Action logits shape:", action_logits.shape)

print("State value:", state_value)
print("State value shape:", state_value.shape)

# Select an action
action = model.select_action(state)

print("Selected action:", action)

def calculate_returns(rewards, gamma):

    returns = []
    G = 0

    # Calculate returns from last step to first
    for reward in reversed(rewards):
        G = reward + gamma * G
        returns.insert(0, G)

    return returns


# Test the function
rewards = [2, 3, 5]
gamma = 0.9

returns = calculate_returns(rewards, gamma)

print("Rewards:", rewards)
print("Discounted Returns:", returns)