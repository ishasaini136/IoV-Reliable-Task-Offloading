
import os
import torch
import numpy as np
import pandas as pd

from environment.offloading_env import IoVOffloadingEnv
from algorithms.ppo.agent import PPOAgent
from algorithms.ppo.rollout_buffer import RolloutBuffer
from algorithms.ppo.gae import compute_gae


# -----------------------------------------
# CONFIGURATION
# -----------------------------------------

NUM_EPISODES = 200
NUM_SERVERS = 3

GAMMA = 1.0
GAE_LAMBDA = 0.95

SAVE_PATH = "models/ppo_model_sumo.pth"
RESULTS_PATH = "results/ppo_training_sumo.csv"


# -----------------------------------------
# CREATE DIRECTORIES
# -----------------------------------------

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)


# -----------------------------------------
# ENVIRONMENT
# -----------------------------------------

env = IoVOffloadingEnv(
    num_servers=NUM_SERVERS,
    w_r=0.5,
    w_t=0.25,
    w_e=0.25
)

state_dim = env.observation_space.shape[0]
action_dim = env.action_space.n

if state_dim != 18:
    raise ValueError(
        f"Expected state dimension 18, got {state_dim}"
    )

agent = PPOAgent(
    state_dim=state_dim,
    action_dim=action_dim
)

print("Observation dimension:", state_dim)
print("Action dimension:", action_dim)
print("SUMO mobility environment loaded.")


# -----------------------------------------
# TRAINING
# -----------------------------------------

episode_results = []

for episode in range(NUM_EPISODES):

    state, info = env.reset()

    buffer = RolloutBuffer()

    done = False
    episode_reward = 0.0

    total_delay = 0.0
    total_energy = 0.0

    successful_tasks = 0
    total_tasks = 0

    local_count = 0
    mec_count = 0
    invalid_count = 0

    reliabilities = []

    # -------------------------------------
    # COLLECT EXPERIENCE
    # -------------------------------------

    while not done:

        action, log_prob, value = agent.select_action(state)

        next_state, reward, terminated, truncated, info = (
            env.step(action)
        )

        done = terminated or truncated

        buffer.add(
            agent.normalize_state(state).numpy(),
            action,
            reward,
            agent.normalize_state(next_state).numpy(),
            log_prob,
            value,
            terminated,
            truncated
        )

        state = next_state

        episode_reward += float(reward)

        total_delay += float(info["delay"])
        total_energy += float(info["energy"])

        successful_tasks += int(info["success"])
        total_tasks += 1

        reliabilities.append(
            float(info["reliability"])
        )

        if info["invalid_action"]:
            invalid_count += 1

        elif action == 0:
            local_count += 1

        else:
            mec_count += 1

    # -------------------------------------
    # RELIABILITY METRICS
    # -------------------------------------

    reliabilities = np.array(reliabilities)

    average_reliability = np.mean(reliabilities)
    minimum_reliability = np.min(reliabilities)
    maximum_reliability = np.max(reliabilities)

    zero_reliability_tasks = np.sum(reliabilities == 0)

    print("\n--- Reliability Diagnostic ---")

    print("Number of tasks:", len(reliabilities))
    print("Zero reliability tasks:", zero_reliability_tasks)
    print("Positive reliability tasks:", np.sum(reliabilities > 0))
    print("Average reliability:", average_reliability)
    print("Minimum reliability:", minimum_reliability)
    print("Maximum reliability:", maximum_reliability)

    print("-------------------------------\n")

    # -------------------------------------
    # CALCULATE NEXT STATE VALUES
    # -------------------------------------

    next_states = torch.tensor(
        np.array(buffer.next_states),
        dtype=torch.float32
    )

    with torch.no_grad():

        next_values = agent.critic(
            next_states
        ).squeeze(-1).numpy()

    # -------------------------------------
    # CALCULATE GAE
    # -------------------------------------

    advantages, returns = compute_gae(
        buffer.rewards,
        buffer.values,
        next_values.tolist(),
        buffer.terminateds,
        buffer.truncateds,
        gamma=GAMMA,
        gae_lambda=GAE_LAMBDA
    )

    # -------------------------------------
    # PPO UPDATE
    # -------------------------------------

    losses = agent.update(
        buffer,
        advantages,
        returns
    )

    # -------------------------------------
    # PERFORMANCE METRICS
    # -------------------------------------

    average_delay = total_delay / total_tasks
    average_energy = total_energy / total_tasks

    success_rate = successful_tasks / total_tasks

    # -------------------------------------
    # SAVE EPISODE RESULTS
    # -------------------------------------

    episode_results.append({

        "episode": episode + 1,

        "reward": episode_reward,

        "average_task_reliability": average_reliability,

        "minimum_reliability": minimum_reliability,

        "maximum_reliability": maximum_reliability,

        "average_delay": average_delay,

        "average_energy": average_energy,

        "total_energy": total_energy,

        "success_rate": success_rate,

        "local_tasks": local_count,

        "mec_tasks": mec_count,

        "invalid_actions": invalid_count,

        "actor_loss": losses["actor_loss"],

        "critic_loss": losses["critic_loss"]

    })

    print(
        f"Episode {episode + 1}/{NUM_EPISODES} | "
        f"Reward: {episode_reward:.4f} | "
        f"Reliability: {average_reliability:.6f} | "
        f"Delay: {average_delay:.6f} | "
        f"Energy: {average_energy:.6f} | "
        f"Success: {success_rate:.2%} | "
        f"Local: {local_count} | "
        f"MEC: {mec_count} | "
        f"Invalid: {invalid_count} | "
        f"Actor Loss: {losses['actor_loss']:.4f} | "
        f"Critic Loss: {losses['critic_loss']:.4f}"
    )


# -----------------------------------------
# SAVE TRAINED MODEL
# -----------------------------------------

torch.save({

    "actor_state_dict": agent.actor.state_dict(),

    "critic_state_dict": agent.critic.state_dict(),

}, SAVE_PATH)


# -----------------------------------------
# SAVE TRAINING RESULTS
# -----------------------------------------

results_df = pd.DataFrame(episode_results)

results_df.to_csv(
    RESULTS_PATH,
    index=False
)


# -----------------------------------------
# COMPLETION
# -----------------------------------------

print("\nPPO SUMO TRAINING COMPLETED!")

print("Model saved at:", SAVE_PATH)

print("Results saved at:", RESULTS_PATH)

env.close()
