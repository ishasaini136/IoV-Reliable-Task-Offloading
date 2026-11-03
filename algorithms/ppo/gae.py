import numpy as np


def compute_gae(
    rewards,
    values,
    next_values,
    terminateds,
    truncateds,
    gamma=0.99,
    gae_lambda=0.95
):

    rewards = np.asarray(rewards, dtype=np.float32)
    values = np.asarray(values, dtype=np.float32)
    next_values = np.asarray(next_values, dtype=np.float32)

    terminateds = np.asarray(terminateds, dtype=bool)
    truncateds = np.asarray(truncateds, dtype=bool)

    # Check input lengths
    n = len(rewards)

    if not (
        len(values) == n
        and len(next_values) == n
        and len(terminateds) == n
        and len(truncateds) == n
    ):
        raise ValueError("All GAE input arrays must have equal length.")

    advantages = np.zeros(n, dtype=np.float32)

    gae = 0.0

    for t in reversed(range(n)):

        # Do not bootstrap after true termination
        bootstrap_mask = 1.0 - float(terminateds[t])

        # Do not carry GAE across episode boundaries
        continuation_mask = 1.0 - float(
            terminateds[t] or truncateds[t]
        )

        delta = (
            rewards[t]
            + gamma * next_values[t] * bootstrap_mask
            - values[t]
        )

        gae = (
            delta
            + gamma * gae_lambda
            * continuation_mask
            * gae
        )

        advantages[t] = gae

    returns = advantages + values

    return advantages.tolist(), returns.tolist()