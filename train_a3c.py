
import torch
import torch.optim as optim
import torch.multiprocessing as mp

from algorithms.a3c import ActorCritic
from environment.offloading_env import IoVOffloadingEnv


# ------------------------------------------------
# STEP 1: Shared Adam Optimizer
# ------------------------------------------------

class SharedAdam(optim.Adam):

    def __init__(self, params, lr=0.001):

        super(SharedAdam, self).__init__(params, lr=lr)

        for group in self.param_groups:

            for param in group["params"]:

                state = self.state[param]

                state["step"] = torch.zeros(
                    (), dtype=torch.float32
                ).share_memory_()

                state["exp_avg"] = torch.zeros_like(
                    param
                ).share_memory_()

                state["exp_avg_sq"] = torch.zeros_like(
                    param
                ).share_memory_()


# ------------------------------------------------
# STEP 2: Worker Function
# ------------------------------------------------

def train_worker(global_model, optimizer, lock, worker_id):

    # Create local network
    local_model = ActorCritic(9, 4)

    # Create IoV environment
    env = IoVOffloadingEnv(
        num_servers=3,
        w_r=0.5,
        w_t=0.25,
        w_e=0.25
    )

    gamma = 0.99
    rollout_steps = 5
    episodes = 10

    for episode in range(episodes):

        state, info = env.reset(
            seed=42 + worker_id * 100 + episode
        )

        terminated = False
        truncated = False
        episode_reward = 0.0

        while not (terminated or truncated):

            # Synchronize local network with global network
            with lock:
                local_model.load_state_dict(
                    global_model.state_dict()
                )

            log_probs = []
            values = []
            rewards = []
            entropies = []

            # Collect rollout
            for step in range(rollout_steps):

                state_tensor = torch.tensor(
                    state, dtype=torch.float32
                )

                action_logits, state_value = local_model(
                    state_tensor
                )

                distribution = torch.distributions.Categorical(
                    logits=action_logits
                )

                action = distribution.sample()

                log_probs.append(
                    distribution.log_prob(action)
                )

                values.append(state_value.squeeze())

                entropies.append(
                    distribution.entropy()
                )

                next_state, reward, terminated, truncated, info = env.step(
                    action.item()
                )

                rewards.append(reward)
                episode_reward += reward
                state = next_state

                if terminated or truncated:
                    break

            # Calculate bootstrap value
            if terminated:

                R = 0.0

            else:

                next_state_tensor = torch.tensor(
                    state, dtype=torch.float32
                )

                with torch.no_grad():

                    _, next_value = local_model(
                        next_state_tensor
                    )

                R = next_value.item()

            # Calculate n-step returns
            returns = []

            for reward in reversed(rewards):

                R = reward + gamma * R

                returns.insert(0, R)

            returns_tensor = torch.tensor(
                returns, dtype=torch.float32
            )

            # Calculate advantages
            values_tensor = torch.stack(values)

            advantages = returns_tensor - values_tensor

            # Actor loss
            log_probs_tensor = torch.stack(log_probs)

            actor_loss = -(
                log_probs_tensor * advantages.detach()
            ).mean()

            # Critic loss
            critic_loss = 0.5 * advantages.pow(2).mean()

            # Entropy
            entropy = torch.stack(entropies).mean()

            # Total loss
            total_loss = (
                actor_loss
                + 0.5 * critic_loss
                - 0.01 * entropy
            )

            # Calculate local gradients
            local_model.zero_grad()

            total_loss.backward()

            # Apply gradients to global network
            with lock:

                optimizer.zero_grad()

                for global_param, local_param in zip(
                    global_model.parameters(),
                    local_model.parameters()
                ):

                    if local_param.grad is not None:

                        global_param.grad = (
                            local_param.grad.detach().clone()
                        )

                optimizer.step()

        print(
            "Worker:", worker_id,
            "| Episode:", episode + 1,
            "| Reward:", round(episode_reward, 4),
            flush=True
        )

    print(
        "Worker", worker_id, "finished.",
        flush=True
    )


# ------------------------------------------------
# STEP 3: Main Training Function
# ------------------------------------------------

def main():

    # Create global Actor-Critic network
    global_model = ActorCritic(
        state_dim=9,
        action_dim=4
    )

    # Share network parameters between processes
    global_model.share_memory()

    # Create shared optimizer
    optimizer = SharedAdam(
        global_model.parameters(),
        lr=0.001
    )

    # Lock for safe global updates
    lock = mp.Lock()

    # Number of workers
    num_workers = 2

    processes = []

    print("Starting A3C Training...")

    # Start workers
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

    # Check worker status
    for process in processes:

        if process.exitcode != 0:

            raise RuntimeError(
                "Worker failed with exit code: "
                + str(process.exitcode)
            )

    # Save trained global network
    torch.save(
        global_model.state_dict(),
        "a3c_model.pth"
    )

    print("\nAll workers completed successfully.")

    print("A3C model saved successfully.")


# ------------------------------------------------
# STEP 4: Program Entry Point
# ------------------------------------------------

if __name__ == "__main__":

    mp.freeze_support()

    mp.set_start_method("spawn", force=True)

    main()
