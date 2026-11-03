
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from algorithms.ppo.networks import Actor, Critic


class PPOAgent:
    def __init__(self, state_dim, action_dim):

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

        self.loss_function = nn.MSELoss()

    def normalize_state(self, state):

        state = torch.as_tensor(
            state, dtype=torch.float32
        )

        return state / self.state_scale

    def select_action(self, state):

        state = self.normalize_state(state)

        with torch.no_grad():
            distribution = self.actor(state)

            action = distribution.sample()
            log_prob = distribution.log_prob(action)
            value = self.critic(state)

        return action.item(), log_prob.item(), value.item()

    def update(
        self,
        buffer,
        advantages,
        returns,
        epochs=10,
        minibatch_size=64,
        clip_epsilon=0.2,
        entropy_coef=0.01
    ):

        # Convert states into tensors
        states = torch.tensor(
            np.asarray(buffer.states),
            dtype=torch.float32
        )

        # Normalize states consistently
        states = states / self.state_scale

        actions = torch.tensor(
            buffer.actions,
            dtype=torch.long
        )

        old_log_probs = torch.tensor(
            buffer.log_probs,
            dtype=torch.float32
        )

        advantages = torch.tensor(
            advantages,
            dtype=torch.float32
        )

        returns = torch.tensor(
            returns,
            dtype=torch.float32
        )

        # Normalize advantages
        advantages = (
            advantages - advantages.mean()
        ) / (advantages.std(unbiased=False) + 1e-8)

        total_actor_loss = 0.0
        total_critic_loss = 0.0
        update_count = 0

        batch_size = len(states)

        for epoch in range(epochs):

            indices = torch.randperm(batch_size)

            for start in range(0, batch_size, minibatch_size):

                end = min(start + minibatch_size, batch_size)

                batch_indices = indices[start:end]

                state_batch = states[batch_indices]
                action_batch = actions[batch_indices]
                old_log_prob_batch = old_log_probs[batch_indices]
                advantage_batch = advantages[batch_indices]
                return_batch = returns[batch_indices]

                # Actor prediction
                distribution = self.actor(state_batch)

                new_log_probs = distribution.log_prob(
                    action_batch
                )

                entropy = distribution.entropy().mean()

                # Probability ratio
                ratio = torch.exp(
                    new_log_probs - old_log_prob_batch
                )

                # PPO clipped objective
                surr1 = ratio * advantage_batch

                surr2 = torch.clamp(
                    ratio,
                    1 - clip_epsilon,
                    1 + clip_epsilon
                ) * advantage_batch

                actor_loss = (
                    -torch.min(surr1, surr2).mean()
                    - entropy_coef * entropy
                )

                # Critic prediction
                predicted_values = self.critic(
                    state_batch
                ).squeeze(-1)

                critic_loss = self.loss_function(
                    predicted_values,
                    return_batch
                )

                # Update Actor
                self.actor_optimizer.zero_grad()

                actor_loss.backward()

                nn.utils.clip_grad_norm_(
                    self.actor.parameters(),
                    max_norm=0.5
                )

                self.actor_optimizer.step()

                # Update Critic
                self.critic_optimizer.zero_grad()

                critic_loss.backward()

                nn.utils.clip_grad_norm_(
                    self.critic.parameters(),
                    max_norm=0.5
                )

                self.critic_optimizer.step()

                total_actor_loss += actor_loss.item()
                total_critic_loss += critic_loss.item()

                update_count += 1

        return {
            "actor_loss": total_actor_loss / update_count,
            "critic_loss": total_critic_loss / update_count
        }

