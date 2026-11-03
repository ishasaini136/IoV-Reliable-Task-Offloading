import torch
import torch.nn as nn
import torch.optim as optim

from algorithms.ppo.networks import Actor, Critic
from algorithms.ppo.gae import compute_gae


class PPOAgent:
    def __init__(self, state_dim, action_dim):

        # Actor and Critic networks
        self.actor = Actor(state_dim, action_dim)
        self.critic = Critic(state_dim)

        # State normalization
        self.state_scale = torch.tensor(
            [1e8, 1e9, 10.0, 1.0, 1e7, 1e9]
            + [1e10] * (state_dim - 6),
            dtype=torch.float32
        )

        # Optimizers
        self.actor_optimizer = optim.Adam(
            self.actor.parameters(), lr=0.0003
        )

        self.critic_optimizer = optim.Adam(
            self.critic.parameters(), lr=0.001
        )

    def normalize_state(self, state):
        state = torch.tensor(state, dtype=torch.float32)
        return state / self.state_scale

    def select_action(self, state):

        state = self.normalize_state(state)

        with torch.no_grad():
            distribution = self.actor(state)
            action = distribution.sample()
            log_prob = distribution.log_prob(action)
            value = self.critic(state)

        return action.item(), log_prob.item(), value.item()