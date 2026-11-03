
import torch
import torch.nn as nn
import torch.nn.functional as F


class ActorCritic(nn.Module):

    def __init__(self, state_dim, action_dim):

        super(ActorCritic, self).__init__()

        # Shared layers
        self.fc1 = nn.Linear(state_dim, 128)
        self.fc2 = nn.Linear(128, 128)

        # Actor output
        self.actor = nn.Linear(128, action_dim)

        # Critic output
        self.critic = nn.Linear(128, 1)

    def forward(self, state):

        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))

        # Actor gives action logits
        action_logits = self.actor(x)

        # Critic gives state value
        state_value = self.critic(x)

        return action_logits, state_value

    def select_action(self, state):

        with torch.no_grad():

            action_logits, _ = self.forward(state)

            probabilities = F.softmax(action_logits, dim=-1)

            distribution = torch.distributions.Categorical(probabilities)

            action = distribution.sample()

        return action.item()
