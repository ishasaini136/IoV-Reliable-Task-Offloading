import torch
from networks import Actor, Critic

state_dim = 9
action_dim = 4

actor = Actor(state_dim, action_dim)
critic = Critic(state_dim)

state = torch.randn(state_dim)

distribution = actor(state)
value = critic(state)

action = distribution.sample()
log_prob = distribution.log_prob(action)

print("Action:", action.item())
print("Action probabilities:", distribution.probs)
print("Log probability:", log_prob.item())
print("State value:", value.item())