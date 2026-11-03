
import torch

from algorithms.a3c import ActorCritic
from environment.offloading_env import IoVOffloadingEnv


def run_episode(env, model=None, seed=1000):

    state, info = env.reset(seed=seed)

    total_reward = 0.0
    terminated = False
    truncated = False

    action_counts = [0, 0, 0, 0]

    while not (terminated or truncated):

        if model is None:
            # Random baseline
            action = env.action_space.sample()

        else:
            # Trained A3C agent
            state_tensor = torch.tensor(
                state, dtype=torch.float32
            )

            with torch.no_grad():
                action_logits, _ = model(state_tensor)
                action = torch.argmax(action_logits).item()

        action_counts[action] += 1

        next_state, reward, terminated, truncated, info = env.step(
            action
        )

        total_reward += reward
        state = next_state

    return total_reward, action_counts


def main():

    # Create environment
    env = IoVOffloadingEnv(
        num_servers=3,
        w_r=0.5,
        w_t=0.25,
        w_e=0.25
    )

    # Load trained A3C model
    model = ActorCritic(9, 4)

    model.load_state_dict(
        torch.load(
            "a3c_model.pth",
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()

    num_episodes = 10

    trained_rewards = []
    random_rewards = []

    total_actions = [0, 0, 0, 0]

    print("\nTRAINED A3C AGENT")
    print("-----------------")

    for episode in range(num_episodes):

        reward, counts = run_episode(
            env,
            model=model,
            seed=1000 + episode
        )

        trained_rewards.append(reward)

        for i in range(4):
            total_actions[i] += counts[i]

        print(
            "Episode:", episode + 1,
            "| Reward:", round(reward, 4)
        )

    print("\nRANDOM BASELINE")
    print("---------------")

    for episode in range(num_episodes):

        reward, _ = run_episode(
            env,
            model=None,
            seed=1000 + episode
        )

        random_rewards.append(reward)

        print(
            "Episode:", episode + 1,
            "| Reward:", round(reward, 4)
        )

    # Calculate average rewards
    trained_average = sum(trained_rewards) / num_episodes

    random_average = sum(random_rewards) / num_episodes

    print("\nFINAL COMPARISON")
    print("----------------")

    print("A3C Average Reward:", round(trained_average, 4))

    print("Random Average Reward:", round(random_average, 4))

    print("\nA3C Action Distribution")

    action_names = [
        "Local Execution",
        "MEC Server 1",
        "MEC Server 2",
        "MEC Server 3"
    ]

    for i in range(4):
        print(action_names[i], ":", total_actions[i])

    if trained_average > random_average:
        print("\nA3C performs better than random baseline.")

    elif trained_average < random_average:
        print("\nA3C performs worse than random baseline.")

    else:
        print("\nA3C and random baseline have equal average rewards.")


if __name__ == "__main__":
    main()
