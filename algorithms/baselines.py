
import copy
import numpy as np


class GreedyBaseline:
    """
    Greedy task-offloading algorithm.

    At every step, evaluates all available actions:
        0 -> Local execution
        1 -> MEC Server 1
        2 -> MEC Server 2
        3 -> MEC Server 3

    Selects the action that provides the maximum immediate reward.
    """

    def __init__(self, env):
        self.env = env

    def select_action(self):

        best_action = 0
        best_reward = float("-inf")

        # Evaluate every possible action
        for action in range(self.env.action_space.n):

            # Work on a temporary environment copy
            temp_env = copy.deepcopy(self.env)

            # Execute the candidate action
            _, reward, terminated, truncated, info = (
                temp_env.step(action)
            )

            # Choose the action with maximum reward
            if reward > best_reward:
                best_reward = reward
                best_action = action

        return best_action


def run_greedy_episode(env):
    """
    Runs one complete episode using the Greedy baseline
    and records performance metrics.
    """

    greedy = GreedyBaseline(env)

    observation, _ = env.reset()

    rewards = []
    delays = []
    energies = []
    reliabilities = []
    successes = []
    actions = []

    terminated = False
    truncated = False

    while not (terminated or truncated):

        # Select action using Greedy
        action = greedy.select_action()

        # Execute selected action in actual environment
        observation, reward, terminated, truncated, info = (
            env.step(action)
        )

        # Store results
        rewards.append(reward)
        delays.append(info["delay"])
        energies.append(info["energy"])
        reliabilities.append(info["reliability"])
        successes.append(info["success"])
        actions.append(action)

    # Calculate final performance metrics
    results = {
        "algorithm": "Greedy",
        "average_reward": float(np.mean(rewards)),
        "average_task_reliability": float(np.mean(reliabilities)),
        "minimum_reliability": float(np.min(reliabilities)),
        "maximum_reliability": float(np.max(reliabilities)),
        "average_delay": float(np.mean(delays)),
        "average_energy": float(np.mean(energies)),
        "total_energy": float(np.sum(energies)),
        "success_rate": float(np.mean(successes) * 100),
        "local_tasks": int(actions.count(0)),
        "mec_server_1_tasks": int(actions.count(1)),
        "mec_server_2_tasks": int(actions.count(2)),
        "mec_server_3_tasks": int(actions.count(3))
    }

    return results


class HEFTBaseline:
    """
    Simplified HEFT-inspired earliest-finish-time baseline.

    Assigns each task to the execution option with the
    minimum estimated completion time.
    """

    def __init__(self, env):
        self.env = env

    def select_action(self):

        task = self.env.tasks.iloc[self.env.current_step]

        data_size = float(task["data_size_bits"])
        cpu_cycles = float(task["cpu_cycles"])

        # Local execution time
        local_time = cpu_cycles / self.env.local_cpu

        best_action = 0
        best_finish_time = local_time

        # Evaluate MEC servers
        for server_index in range(self.env.num_servers):

            available_cpu = self.env.server_capacities[server_index]

            if available_cpu < self.env.min_server_cpu:
                continue

            allocated_cpu = (
                available_cpu * self.env.cpu_allocation_fraction
            )

            if allocated_cpu <= 0:
                continue

            transmission_time = (
                data_size / self.env.transmission_rate
            )

            execution_time = cpu_cycles / allocated_cpu

            finish_time = transmission_time + execution_time

            if finish_time < best_finish_time:

                best_finish_time = finish_time
                best_action = server_index + 1

        return best_action


def run_heft_episode(env):

    heft = HEFTBaseline(env)

    observation, _ = env.reset()

    rewards = []
    delays = []
    energies = []
    reliabilities = []
    successes = []
    actions = []

    terminated = False
    truncated = False

    while not (terminated or truncated):

        action = heft.select_action()

        observation, reward, terminated, truncated, info = (
            env.step(action)
        )

        rewards.append(reward)
        delays.append(info["delay"])
        energies.append(info["energy"])
        reliabilities.append(info["reliability"])
        successes.append(info["success"])
        actions.append(action)

    return {
        "algorithm": "HEFT",
        "average_reward": float(np.mean(rewards)),
        "average_task_reliability": float(np.mean(reliabilities)),
        "minimum_reliability": float(np.min(reliabilities)),
        "maximum_reliability": float(np.max(reliabilities)),
        "average_delay": float(np.mean(delays)),
        "average_energy": float(np.mean(energies)),
        "total_energy": float(np.sum(energies)),
        "success_rate": float(np.mean(successes) * 100),
        "local_tasks": int(actions.count(0)),
        "mec_server_1_tasks": int(actions.count(1)),
        "mec_server_2_tasks": int(actions.count(2)),
        "mec_server_3_tasks": int(actions.count(3))
    }


# ============================================================
# FFY BASELINE: FEASIBILITY-FIRST YIELD
# ============================================================

def select_ffy_action(env):
    """
    Project-defined FFY heuristic.

    Priority:
    1. Prefer successful task execution.
    2. Minimize task delay.
    3. Minimize energy consumption.
    4. Prefer higher reliability when other metrics are tied.
    """

    candidate_results = []

    for action in range(env.action_space.n):

        temp_env = copy.deepcopy(env)

        _, reward, terminated, truncated, info = temp_env.step(action)

        success = bool(info.get("success", False))
        delay = float(info.get("delay", float("inf")))
        energy = float(info.get("energy", float("inf")))
        reliability = float(info.get("reliability", 0.0))

        score = (
            not success,
            delay,
            energy,
            -reliability
        )

        candidate_results.append((score, action))

    candidate_results.sort(key=lambda item: item[0])

    return candidate_results[0][1]


def run_ffy_episode(env):

    observation, _ = env.reset()

    rewards = []
    delays = []
    energies = []
    reliabilities = []
    successes = []
    actions = []

    terminated = False
    truncated = False

    while not (terminated or truncated):

        action = select_ffy_action(env)

        observation, reward, terminated, truncated, info = env.step(action)

        rewards.append(reward)
        delays.append(info["delay"])
        energies.append(info["energy"])
        reliabilities.append(info["reliability"])
        successes.append(info["success"])
        actions.append(action)

    return {
        "algorithm": "FFY",
        "average_reward": float(np.mean(rewards)),
        "average_task_reliability": float(np.mean(reliabilities)),
        "minimum_reliability": float(np.min(reliabilities)),
        "maximum_reliability": float(np.max(reliabilities)),
        "average_delay": float(np.mean(delays)),
        "average_energy": float(np.mean(energies)),
        "total_energy": float(np.sum(energies)),
        "success_rate": float(np.mean(successes) * 100),
        "local_tasks": int(actions.count(0)),
        "mec_server_1_tasks": int(actions.count(1)),
        "mec_server_2_tasks": int(actions.count(2)),
        "mec_server_3_tasks": int(actions.count(3))
    }


# ============================================================
# RELIABLE OFFLOADING BASELINE
# ============================================================

def select_reliable_action(env):
    """
    Project-defined reliability-aware offloading heuristic.

    Priority:
    1. Maximize task reliability.
    2. Prefer successful execution.
    3. Minimize delay.
    4. Minimize energy consumption.
    """

    candidate_results = []

    for action in range(env.action_space.n):

        temp_env = copy.deepcopy(env)

        _, reward, terminated, truncated, info = temp_env.step(action)

        reliability = float(info.get("reliability", 0.0))
        success = bool(info.get("success", False))
        delay = float(info.get("delay", float("inf")))
        energy = float(info.get("energy", float("inf")))

        score = (
            -reliability,
            not success,
            delay,
            energy
        )

        candidate_results.append((score, action))

    candidate_results.sort(key=lambda item: item[0])

    return candidate_results[0][1]


def run_reliable_episode(env):

    observation, _ = env.reset()

    rewards = []
    delays = []
    energies = []
    reliabilities = []
    successes = []
    actions = []

    terminated = False
    truncated = False

    while not (terminated or truncated):

        action = select_reliable_action(env)

        observation, reward, terminated, truncated, info = env.step(action)

        rewards.append(reward)
        delays.append(info["delay"])
        energies.append(info["energy"])
        reliabilities.append(info["reliability"])
        successes.append(info["success"])
        actions.append(action)

    return {
        "algorithm": "Reliable Offloading",
        "average_reward": float(np.mean(rewards)),
        "average_task_reliability": float(np.mean(reliabilities)),
        "minimum_reliability": float(np.min(reliabilities)),
        "maximum_reliability": float(np.max(reliabilities)),
        "average_delay": float(np.mean(delays)),
        "average_energy": float(np.mean(energies)),
        "total_energy": float(np.sum(energies)),
        "success_rate": float(np.mean(successes) * 100),
        "local_tasks": int(actions.count(0)),
        "mec_server_1_tasks": int(actions.count(1)),
        "mec_server_2_tasks": int(actions.count(2)),
        "mec_server_3_tasks": int(actions.count(3))
    }
