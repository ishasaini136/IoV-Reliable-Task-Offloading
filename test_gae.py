from algorithms.ppo.gae import compute_gae

rewards = [1, 2, 3]
values = [0.5, 0.6, 0.7]
next_values = [0.6, 0.7, 0.0]
dones = [0, 0, 1]

advantages, returns = compute_gae(
    rewards, values, next_values, dones
)
print("Advantages:", advantages)
print("Returns:", returns)