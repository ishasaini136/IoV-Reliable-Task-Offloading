def compute_gae(rewards, values, next_values,
                terminateds, truncateds,
                gamma=0.99, gae_lambda=0.95):

    advantages = []
    gae = 0

    for t in reversed(range(len(rewards))):

        delta = (
            rewards[t]
            + gamma * next_values[t] * (1 - terminateds[t])
            - values[t]
        )

        episode_end = terminateds[t] or truncateds[t]

        gae = (
            delta
            + gamma * gae_lambda * (1 - episode_end) * gae
        )

        advantages.insert(0, gae)

    returns = [
        advantages[t] + values[t]
        for t in range(len(advantages))
    ]

    return advantages, returns