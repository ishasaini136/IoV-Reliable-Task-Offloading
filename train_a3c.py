import csv
import torch
import torch.optim as optim
import torch.multiprocessing as mp

from algorithms.a3c import ActorCritic
from environment.offloading_env import IoVOffloadingEnv


# Shared Adam Optimizer
class SharedAdam(optim.Adam):

    def __init__(self, params, lr=0.001):
        super(SharedAdam, self).__init__(params, lr=lr)

        # Initialize optimizer states in shared memory
        for group in self.param_groups:
            for p in group["params"]:
                state = self.state[p]

                state["step"] = torch.zeros(1)
                state["exp_avg"] = torch.zeros_like(p.data)
                state["exp_avg_sq"] = torch.zeros_like(p.data)

                state["step"].share_memory_()
                state["exp_avg"].share_memory_()
                state["exp_avg_sq"].share_memory_()


# Worker Function
def train_worker(global_model, optimizer, lock, worker_id):

    local_model = ActorCritic(9, 4)

    env = IoVOffloadingEnv(
        w_r=0.5,
        w_t=0.25,
        w_e=0.25
    )

    gamma = 0.99
    rollout_steps = 5
    episodes = 100

    for episode in range(episodes):

        state, _ = env.reset()
        episode_reward = 0.0

        terminated = False
        truncated = False

        while not (terminated or truncated):

            # Synchronize local model with global model
            with lock:
                local_model.load_state_dict(global_model.state_dict())

            log_probs = []
            values = []
            rewards = []
            entropies = []

            # Collect rollout
            for step in range(rollout_steps):

                state_tensor = torch.FloatTensor(state).unsqueeze(0)

                action_logits, value = local_model(state_tensor)

                distribution = torch.distributions.Categorical(
                    logits=action_logits
                )

                action = distribution.sample()

                log_prob = distribution.log_prob(action)
                entropy = distribution.entropy()

                next_state, reward, terminated, truncated, info = env.step(
                    action.item()
                )

                log_probs.append(log_prob.squeeze())
                values.append(value.squeeze())
                rewards.append(reward)
                entropies.append(entropy.squeeze())

                episode_reward += reward
                state = next_state

                if terminated or truncated:
                    break

            # Calculate bootstrap value
            if terminated:
                R = 0.0
            else:
                with torch.no_grad():
                    next_state_tensor = torch.FloatTensor(
                        state
                    ).unsqueeze(0)

                    _, next_value = local_model(next_state_tensor)
                    R = next_value.item()

            # Calculate discounted returns
            returns = []

            for reward in reversed(rewards):
                R = reward + gamma * R
                returns.append(R)

            returns.reverse()

            returns = torch.tensor(
                returns,
                dtype=torch.float32
            )

            values = torch.stack(values)
            log_probs = torch.stack(log_probs)
            entropies = torch.stack(entropies)

            # Calculate advantages
            advantages = returns - values

            # Calculate losses
            actor_loss = -(
                log_probs * advantages.detach()
            ).mean()

            critic_loss = 0.5 * advantages.pow(2).mean()

            entropy = entropies.mean()

            total_loss = (
                actor_loss
                + 0.5 * critic_loss
                - 0.01 * entropy
            )

            # Calculate local gradients
            local_model.zero_grad()
            total_loss.backward()

            # Update global model
            with lock:

                optimizer.zero_grad()

                for global_param, local_param in zip(
                    global_model.parameters(),
                    local_model.parameters()
                ):
                    global_param.grad = local_param.grad

                optimizer.step()

            if terminated or truncated:
                break

        # Print episode reward
        print(
            f"Worker: {worker_id} | "
            f"Episode: {episode + 1} | "
            f"Reward: {episode_reward:.4f}",
            flush=True
        )

        # Save episode reward in CSV
        with lock:
            with open(
                "a3c_training.csv",
                "a",
                newline=""
            ) as file:

                writer = csv.writer(file)

                writer.writerow([
                    worker_id,
                    episode + 1,
                    episode_reward
                ])

    env.close()


# Main Function
def main():

    global_model = ActorCritic(9, 4)
    global_model.share_memory()

    optimizer = SharedAdam(
        global_model.parameters(),
        lr=0.001
    )

    lock = mp.Lock()

    num_workers = 2

    # Create CSV file and write header
    with open(
        "a3c_training.csv",
        "w",
        newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "Worker",
            "Episode",
            "Total Reward"
        ])

    # Start workers
    processes = []

    for worker_id in range(num_workers):

        process = mp.Process(
            target=train_worker,
            args=(
                global_model,
                optimizer,
                lock,
                worker_id
            )
        )

        process.start()
        processes.append(process)

    # Wait for workers to finish
    for process in processes:
        process.join()

    # Check worker errors
    for process in processes:
        if process.exitcode != 0:
            raise RuntimeError(
                f"Worker process failed with exit code {process.exitcode}"
            )

    # Save trained model
    torch.save(
        global_model.state_dict(),
        "a3c_model.pth"
    )

    print("\nTraining completed!")
    print("Model saved as a3c_model.pth")
    print("Training rewards saved as a3c_training.csv")


if __name__ == "__main__":

    mp.freeze_support()
    mp.set_start_method("spawn", force=True)

    main()