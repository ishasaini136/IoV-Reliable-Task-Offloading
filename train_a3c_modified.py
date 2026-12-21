import os
import csv
import random
import numpy as np
import torch
import torch.nn.functional as F
import torch.multiprocessing as mp

from torch.distributions import Categorical

from algorithms.a3c import ActorCritic
from environment.offloading_env import IoVOffloadingEnv


STATE_DIM = 18
ACTION_DIM = 4

NUM_WORKERS = 2
EPISODES = 100                 # per worker; 2 workers = 200 episodes total
EPISODE_STEPS = 1000            # each episode must process all 1000 tasks
BASE_SEED = 42

GAMMA = 0.99
ROLLOUT_STEPS = 5

LEARNING_RATE = 0.0001
ENTROPY_COEFFICIENT = 0.01
VALUE_LOSS_COEFFICIENT = 0.5

CSV_FILE = "results/a3c_training_sumo_v2.csv"
MODEL_FILE = "models/a3c_model_sumo_v2.pth"


class SharedAdam(torch.optim.Adam):

    def __init__(self, params, lr=LEARNING_RATE):

        super().__init__(params, lr=lr)

        for group in self.param_groups:
            for p in group["params"]:

                state = self.state[p]

                state["step"] = torch.zeros(1)
                state["exp_avg"] = torch.zeros_like(p.data)
                state["exp_avg_sq"] = torch.zeros_like(p.data)

                state["step"].share_memory_()
                state["exp_avg"].share_memory_()
                state["exp_avg_sq"].share_memory_()


def train_worker(
    global_model,
    optimizer,
    optimizer_lock,
    csv_lock,
    worker_id
):

    # Give each worker a different, reproducible random stream.
    worker_seed = BASE_SEED + worker_id
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)

    env = IoVOffloadingEnv(
        w_r=0.5,
        w_t=0.25,
        w_e=0.25,
        num_servers=3
    )

    if env.observation_space.shape[0] != STATE_DIM:
        raise ValueError(
            f"Expected observation dimension {STATE_DIM}, "
            f"but received {env.observation_space.shape[0]}"
        )

    local_model = ActorCritic(STATE_DIM, ACTION_DIM)

    local_model.load_state_dict(global_model.state_dict())

    for episode in range(EPISODES):

        state, _ = env.reset()

        episode_reward = 0.0

        reliability_values = []
        delay_values = []
        energy_values = []
        success_values = []

        actor_losses = []
        critic_losses = []

        local_count = 0
        mec_count = 0
        invalid_count = 0

        done = False

        while not done:

            states = []
            rewards = []
            log_probs = []
            values = []
            entropies = []

            local_model.zero_grad(set_to_none=True)

            for _ in range(ROLLOUT_STEPS):

                state_tensor = torch.tensor(
                    state,
                    dtype=torch.float32
                )

                action_logits, state_value = local_model(
                    state_tensor
                )

                distribution = Categorical(
                    logits=action_logits
                )

                action = distribution.sample()

                log_prob = distribution.log_prob(action)
                entropy = distribution.entropy()

                next_state, reward, terminated, truncated, info = (
                    env.step(action.item())
                )

                done = terminated or truncated

                states.append(state_tensor)
                rewards.append(float(reward))
                log_probs.append(log_prob)
                values.append(state_value.squeeze())
                entropies.append(entropy)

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

                if info["invalid_action"]:
                    invalid_count += 1
                elif action.item() == 0:
                    local_count += 1
                else:
                    mec_count += 1

                episode_reward += float(reward)

                state = next_state

                if done:
                    break

            if done:

                next_value = torch.tensor(0.0)

            else:

                with torch.no_grad():

                    next_state_tensor = torch.tensor(
                        state,
                        dtype=torch.float32
                    )

                    _, next_value = local_model(
                        next_state_tensor
                    )

                    next_value = next_value.squeeze()

            returns = []

            R = next_value

            for reward in reversed(rewards):

                R = reward + GAMMA * R
                returns.insert(0, R)

            returns = torch.stack(returns)
            values = torch.stack(values)
            log_probs = torch.stack(log_probs)
            entropies = torch.stack(entropies)

            advantages = returns - values

            actor_loss = -(
                log_probs * advantages.detach()
            ).mean()

            critic_loss = F.mse_loss(
                values,
                returns.detach()
            )

            entropy_loss = entropies.mean()

            total_loss = (
                actor_loss
                + VALUE_LOSS_COEFFICIENT * critic_loss
                - ENTROPY_COEFFICIENT * entropy_loss
            )

            actor_losses.append(actor_loss.item())
            critic_losses.append(critic_loss.item())

            total_loss.backward()

            torch.nn.utils.clip_grad_norm_(
                local_model.parameters(),
                max_norm=40.0
            )

            with optimizer_lock:

                optimizer.zero_grad(set_to_none=True)

                for local_param, global_param in zip(
                    local_model.parameters(),
                    global_model.parameters()
                ):

                    if local_param.grad is not None:
                        global_param.grad = local_param.grad.detach().clone()
                    else:
                        global_param.grad = None

                optimizer.step()

                local_model.load_state_dict(
                    global_model.state_dict()
                )

        steps = len(reliability_values)

        # Do not silently train on incomplete episodes.
        if steps != EPISODE_STEPS:
            env.close()
            raise RuntimeError(
                f"Worker {worker_id}, episode {episode + 1}: "
                f"expected {EPISODE_STEPS} task steps, got {steps}. "
                "Check num_tasks/max_steps in offloading_env.py."
            )

        average_reliability = (
            sum(reliability_values) / steps if steps else 0.0
        )

        minimum_reliability = (
            min(reliability_values) if steps else 0.0
        )

        maximum_reliability = (
            max(reliability_values) if steps else 0.0
        )

        average_delay = (
            sum(delay_values) / steps if steps else 0.0
        )

        average_energy = (
            sum(energy_values) / steps if steps else 0.0
        )

        total_energy = sum(energy_values)

        success_rate = (
            sum(success_values) / steps if steps else 0.0
        )

        average_actor_loss = (
            sum(actor_losses) / len(actor_losses)
            if actor_losses else 0.0
        )

        average_critic_loss = (
            sum(critic_losses) / len(critic_losses)
            if critic_losses else 0.0
        )

        row = [
            worker_id,
            episode + 1,
            episode_reward,
            average_reliability,
            minimum_reliability,
            maximum_reliability,
            average_delay,
            average_energy,
            total_energy,
            success_rate,
            average_actor_loss,
            average_critic_loss,
            local_count,
            mec_count,
            invalid_count
        ]

        with csv_lock:

            with open(
                CSV_FILE,
                mode="a",
                newline=""
            ) as file:

                writer = csv.writer(file)
                writer.writerow(row)

        print(
            f"Worker {worker_id} | "
            f"Episode {episode + 1}/{EPISODES} | "
            f"Reward: {episode_reward:.4f} | "
            f"Reliability: {average_reliability:.4f} | "
            f"Success: {success_rate:.4f} | "
            f"Local: {local_count} | "
            f"MEC: {mec_count} | "
            f"Invalid: {invalid_count}",
            flush=True
        )

    env.close()


def main():

    random.seed(BASE_SEED)
    np.random.seed(BASE_SEED)
    torch.manual_seed(BASE_SEED)

    os.makedirs("results", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    global_model = ActorCritic(
        STATE_DIM,
        ACTION_DIM
    )

    global_model.share_memory()

    optimizer = SharedAdam(
        global_model.parameters(),
        lr=LEARNING_RATE
    )

    optimizer_lock = mp.Lock()
    csv_lock = mp.Lock()

    with open(
        CSV_FILE,
        mode="w",
        newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "worker",
            "episode",
            "reward",
            "average_task_reliability",
            "minimum_reliability",
            "maximum_reliability",
            "average_delay",
            "average_energy",
            "total_energy",
            "success_rate",
            "actor_loss",
            "critic_loss",
            "local_tasks",
            "mec_tasks",
            "invalid_actions"
        ])

    processes = []

    for worker_id in range(NUM_WORKERS):

        process = mp.Process(
            target=train_worker,
            args=(
                global_model,
                optimizer,
                optimizer_lock,
                csv_lock,
                worker_id
            )
        )

        process.start()
        processes.append(process)

    for process in processes:
        process.join()

    failed_workers = [
        process.exitcode
        for process in processes
        if process.exitcode != 0
    ]

    if failed_workers:

        raise RuntimeError(
            f"A3C worker(s) failed. Exit codes: {failed_workers}"
        )

    torch.save(
        global_model.state_dict(),
        MODEL_FILE
    )

    print("\nA3C TRAINING COMPLETED.")
    print(f"CSV saved: {CSV_FILE}")
    print(f"Model saved: {MODEL_FILE}")


if __name__ == "__main__":

    mp.freeze_support()

    mp.set_start_method(
        "spawn",
        force=True
    )

    main()