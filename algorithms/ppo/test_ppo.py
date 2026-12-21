import torch
import numpy as np
import pandas as pd

from environment.offloading_env import IoVOffloadingEnv
from algorithms.ppo.agent import PPOAgent


# -----------------------------------------
# CONFIGURATION
# -----------------------------------------

NUM_EPISODES = 200

MODEL_PATH = "models/ppo_model_sumo.pth"
RESULTS_PATH = "results/ppo_results_sumo.csv"

device = torch.device("cpu")


# -----------------------------------------
# ENVIRONMENT
# -----------------------------------------

env = IoVOffloadingEnv(
    num_servers=3,
    w_r=0.5,
    w_t=0.25,
    w_e=0.25
)


# -----------------------------------------
# AGENT
# -----------------------------------------

state_dim = env.observation_space.shape[0]
action_dim = env.action_space.n

if state_dim != 18:
    raise ValueError(
        f"Expected state dimension 18, got {state_dim}"
    )

agent = PPOAgent(state_dim, action_dim)


# -----------------------------------------
# LOAD TRAINED PPO MODEL
# -----------------------------------------

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=True
)

agent.actor.load_state_dict(
    checkpoint["actor_state_dict"]
)

agent.critic.load_state_dict(
    checkpoint["critic_state_dict"]
)

agent.actor.eval()
agent.critic.eval()

print("Trained PPO model loaded successfully.")


# -----------------------------------------
# EVALUATION
# -----------------------------------------

results = []

for episode in range(NUM_EPISODES):

    state, info = env.reset(seed=42)

    total_reward = 0
    total_delay = 0
    total_energy = 0

    reliabilities = []

    success_count = 0
    local_count = 0
    mec_count = 0
    invalid_count = 0
    total_tasks = 0

    done = False

    while not done:

        normalized_state = agent.normalize_state(state)

        with torch.no_grad():
            distribution = agent.actor(normalized_state)
            action = torch.argmax(distribution.probs).item()

        next_state, reward, terminated, truncated, info = env.step(action)

        done = terminated or truncated

        total_reward += reward
        total_delay += info["delay"]
        total_energy += info["energy"]

        reliabilities.append(info["reliability"])

        success_count += int(info["success"])
        invalid_count += int(info["invalid_action"])

        if action == 0:
            local_count += 1
        elif not info["invalid_action"]:
            mec_count += 1

        total_tasks += 1

        state = next_state

    results.append({
        "episode": episode + 1,
        "reward": total_reward,
        "average_task_reliability": np.mean(reliabilities),
        "minimum_reliability": np.min(reliabilities),
        "maximum_reliability": np.max(reliabilities),
        "average_delay": total_delay / total_tasks,
        "average_energy": total_energy / total_tasks,
        "total_energy": total_energy,
        "success_rate": 100 * success_count / total_tasks,
        "local_tasks": local_count,
        "mec_tasks": mec_count,
        "invalid_actions": invalid_count
    })

    if (episode + 1) % 20 == 0:
        print(
            f"Completed episode {episode + 1}/{NUM_EPISODES}"
        )


# -----------------------------------------
# SAVE RESULTS
# -----------------------------------------

df = pd.DataFrame(results)

df.to_csv(RESULTS_PATH, index=False)

print("\n===== PPO EVALUATION COMPLETED =====")
print("Saved:", RESULTS_PATH)

print("\nAverage Results:")
print(df.drop(columns=["episode"]).mean())

env.close()