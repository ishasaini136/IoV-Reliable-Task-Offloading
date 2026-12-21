import os
import torch
import pandas as pd

from algorithms.a3c import ActorCritic
from environment.offloading_env import IoVOffloadingEnv


STATE_DIM = 18
ACTION_DIM = 4

NUM_EPISODES = 200

MODEL_FILE = "models/a3c_model_sumo.pth"
CSV_FILE = "results/a3c_results_sumo.csv"


def run_episode(env, model):

    state, _ = env.reset()

    total_reward = 0.0

    reliability_values = []
    delay_values = []
    energy_values = []
    success_values = []

    local_count = 0
    mec_count = 0
    invalid_count = 0

    terminated = False
    truncated = False

    while not (terminated or truncated):

        state_tensor = torch.tensor(
            state,
            dtype=torch.float32
        )

        with torch.no_grad():

            action_logits, _ = model(state_tensor)

            action = torch.argmax(action_logits).item()

        next_state, reward, terminated, truncated, info = (
            env.step(action)
        )

        total_reward += float(reward)

        reliability_values.append(
            float(info["reliability"])
        )

        delay_values.append(
            float(info["delay"])
        )

        energy_values.append(
            float(info["energy"])
        )

        success_values.append(
            float(info["success"])
        )

        if info.get("invalid_action", False):

            invalid_count += 1

        elif action == 0:

            local_count += 1

        else:

            mec_count += 1

        state = next_state

    steps = len(reliability_values)

    return {

        "reward": total_reward,

        "average_task_reliability": sum(
            reliability_values
        ) / steps,

        "minimum_reliability": min(
            reliability_values
        ),

        "maximum_reliability": max(
            reliability_values
        ),

        "average_delay": sum(
            delay_values
        ) / steps,

        "average_energy": sum(
            energy_values
        ) / steps,

        "total_energy": sum(energy_values),

        "success_rate": (
            sum(success_values) / steps
        ) * 100,

        "local_tasks": local_count,

        "mec_tasks": mec_count,

        "invalid_actions": invalid_count
    }


def main():

    os.makedirs("results", exist_ok=True)

    env = IoVOffloadingEnv(
        num_servers=3,
        w_r=0.5,
        w_t=0.25,
        w_e=0.25
    )

    if env.observation_space.shape[0] != STATE_DIM:

        raise ValueError(
            f"Expected state dimension {STATE_DIM}, "
            f"got {env.observation_space.shape[0]}"
        )

    # Load trained A3C model
    model = ActorCritic(STATE_DIM, ACTION_DIM)

    checkpoint = torch.load(
        MODEL_FILE,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(checkpoint)

    model.eval()

    print("Trained A3C model loaded successfully.")

    episode_results = []

    for episode in range(NUM_EPISODES):

        result = run_episode(env, model)

        result["episode"] = episode + 1

        episode_results.append(result)

        if (episode + 1) % 20 == 0:

            print(
                f"Completed episode "
                f"{episode + 1}/{NUM_EPISODES}"
            )

    # Save CSV
    results_df = pd.DataFrame(episode_results)

    results_df = results_df[
        [
            "episode",
            "reward",
            "average_task_reliability",
            "minimum_reliability",
            "maximum_reliability",
            "average_delay",
            "average_energy",
            "total_energy",
            "success_rate",
            "local_tasks",
            "mec_tasks",
            "invalid_actions"
        ]
    ]

    results_df.to_csv(
        CSV_FILE,
        index=False
    )

    print("\n======================================")
    print("A3C EVALUATION COMPLETED")
    print("======================================")

    print(f"Saved: {CSV_FILE}")

    print("\nAverage Results:")

    print(
        results_df.drop(
            columns=["episode"]
        ).mean()
    )

    env.close()


if __name__ == "__main__":
    main()