
import csv
import os
import torch
import torch.nn.functional as F
import torch.multiprocessing as mp

from torch.distributions import Categorical

from algorithms.a3c import ActorCritic
from environment.offloading_env import IoVOffloadingEnv


# ============================================================
# CONFIGURATION
# ============================================================

STATE_DIM = 9
ACTION_DIM = 4

NUM_WORKERS = 2
EPISODES = 100

GAMMA = 0.99
ROLLOUT_STEPS = 5

LEARNING_RATE = 0.0001
ENTROPY_COEFFICIENT = 0.01
VALUE_LOSS_COEFFICIENT = 0.5

CSV_FILE = "a3c_training.csv"
MODEL_FILE = "a3c_model.pth"


# ============================================================
# SHARED ADAM OPTIMIZER
# ============================================================

class SharedAdam(torch.optim.Adam):

    def __init__(self, params, lr=LEARNING_RATE):

        super().__init__(params, lr=lr)

        for group in self.param_groups:

            for p in group["params"]:

                state = self.state[p]

                state["step"] = torch.zeros(
                    1,
                    dtype=torch.float32
                )

                state["exp_avg"] = torch.zeros_like(p.data)

                state["exp_avg_sq"] = torch.zeros_like(p.data)

                state["step"].share_memory_()
                state["exp_avg"].share_memory_()
                state["exp_avg_sq"].share_memory_()


# ============================================================
# TRAINING WORKER
# ============================================================

def train_worker(
    global_model,
    optimizer,
    optimizer_lock,
    csv_lock,
    worker_id
):

    # --------------------------------------------------------
    # Initialize environment
    # --------------------------------------------------------

    env = IoVOffloadingEnv(
        w_r=0.5,
        w_t=0.25,
        w_e=0.25,
        num_servers=3
    )

    # Compatibility alias for the environment's reliability call.
    # This does not modify mathematical_model.py or offloading_env.py.
    if not hasattr(env, "server_failure_rate"):
        env.server_failure_rate = env.execution_error_rate

    local_model = ActorCritic(
        STATE_DIM,
        ACTION_DIM
    )

    local_model.load_state_dict(global_model.state_dict())

    # --------------------------------------------------------
    # Training episodes
    # --------------------------------------------------------

    for episode in range(EPISODES):

        state, _ = env.reset()

        episode_reward = 0.0

        reliability_values = []
        delay_values = []
        energy_values = []
        success_values = []

        actor_losses = []
        critic_losses = []

        done = False

        while not done:

            states = []
            actions = []
            rewards = []
            log_probs = []
            values = []
            entropies = []

            # ------------------------------------------------
            # Collect rollout
            # ------------------------------------------------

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

                # Store rollout data
                states.append(state_tensor)
                actions.append(action)
                rewards.append(reward)
                log_probs.append(log_prob)
                values.append(state_value.squeeze())
                entropies.append(entropy)

                # Store environment metrics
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

                episode_reward += reward

                state = next_state

                if done:
                    break

            # ------------------------------------------------
            # Calculate bootstrap value
            # ------------------------------------------------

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

            # ------------------------------------------------
            # Calculate discounted returns
            # ------------------------------------------------

            returns = []

            R = next_value

            for reward in reversed(rewards):

                R = reward + GAMMA * R

                returns.insert(0, R)

            returns = torch.stack(returns)

            values = torch.stack(values)

            log_probs = torch.stack(log_probs)

            entropies = torch.stack(entropies)

            # ------------------------------------------------
            # Calculate advantages
            # ------------------------------------------------

            advantages = returns - values

            # ------------------------------------------------
            # Actor loss
            # ------------------------------------------------

            actor_loss = -(
                log_probs * advantages.detach()
            ).mean()

            # ------------------------------------------------
            # Critic loss
            # ------------------------------------------------

            critic_loss = F.mse_loss(
                values,
                returns.detach()
            )

            # ------------------------------------------------
            # Entropy regularization
            # ------------------------------------------------

            entropy_loss = entropies.mean()

            # ------------------------------------------------
            # Total loss
            # ------------------------------------------------

            total_loss = (
                actor_loss
                + VALUE_LOSS_COEFFICIENT * critic_loss
                - ENTROPY_COEFFICIENT * entropy_loss
            )

            actor_losses.append(
                actor_loss.item()
            )

            critic_losses.append(
                critic_loss.item()
            )

            # ------------------------------------------------
            # Update global model
            # ------------------------------------------------

            optimizer.zero_grad()

            total_loss.backward()

            torch.nn.utils.clip_grad_norm_(
                local_model.parameters(),
                max_norm=40.0
            )

            with optimizer_lock:

                # Transfer local gradients to global model
                for local_param, global_param in zip(
                    local_model.parameters(),
                    global_model.parameters()
                ):

                    global_param._grad = (
                        local_param.grad.clone()
                        if local_param.grad is not None
                        else None
                    )

                optimizer.step()

                # Synchronize local model
                local_model.load_state_dict(
                    global_model.state_dict()
                )

        # ====================================================
        # EPISODE METRICS
        # ====================================================

        average_reliability = (
            sum(reliability_values) / len(reliability_values)
            if reliability_values else 0.0
        )

        minimum_reliability = (
            min(reliability_values)
            if reliability_values else 0.0
        )

        maximum_reliability = (
            max(reliability_values)
            if reliability_values else 0.0
        )

        average_delay = (
            sum(delay_values) / len(delay_values)
            if delay_values else 0.0
        )

        average_energy = (
            sum(energy_values) / len(energy_values)
            if energy_values else 0.0
        )

        total_energy = sum(energy_values)

        success_rate = (
            sum(success_values) / len(success_values)
            if success_values else 0.0
        )

        average_actor_loss = (
            sum(actor_losses) / len(actor_losses)
            if actor_losses else 0.0
        )

        average_critic_loss = (
            sum(critic_losses) / len(critic_losses)
            if critic_losses else 0.0
        )

        # ====================================================
        # SAVE CSV RECORD
        # ====================================================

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
            average_critic_loss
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
            f"Success: {success_rate:.4f}"
        )

    env.close()


# ============================================================
# MAIN FUNCTION
# ============================================================

def main():

    # Remove previous CSV to avoid mixing old and new records
    if os.path.exists(CSV_FILE):
        os.remove(CSV_FILE)

    # --------------------------------------------------------
    # Initialize global model
    # --------------------------------------------------------

    global_model = ActorCritic(
        STATE_DIM,
        ACTION_DIM
    )

    global_model.share_memory()

    # --------------------------------------------------------
    # Initialize optimizer
    # --------------------------------------------------------

    optimizer = SharedAdam(
        global_model.parameters(),
        lr=LEARNING_RATE
    )

    # --------------------------------------------------------
    # Multiprocessing locks
    # --------------------------------------------------------

    optimizer_lock = mp.Lock()

    csv_lock = mp.Lock()

    # --------------------------------------------------------
    # Create CSV file and header
    # --------------------------------------------------------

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
            "critic_loss"
        ])

    # --------------------------------------------------------
    # Start workers
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Wait for workers
    # --------------------------------------------------------

    for process in processes:

        process.join()

    # --------------------------------------------------------
    # Check worker status
    # --------------------------------------------------------

    failed_workers = [
        process.exitcode
        for process in processes
        if process.exitcode != 0
    ]

    if failed_workers:

        raise RuntimeError(
            f"A3C worker(s) failed. Exit codes: {failed_workers}"
        )

    # --------------------------------------------------------
    # Save trained model
    # --------------------------------------------------------

    torch.save(
        global_model.state_dict(),
        MODEL_FILE
    )

    print("\nA3C TRAINING COMPLETED SUCCESSFULLY.")

    print(f"CSV saved: {CSV_FILE}")

    print(f"Model saved: {MODEL_FILE}")


# ============================================================
# EXECUTION
# ============================================================

if __name__ == "__main__":

    mp.freeze_support()

    mp.set_start_method(
        "spawn",
        force=True
    )

    main()
