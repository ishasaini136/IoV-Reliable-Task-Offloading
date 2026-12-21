
import copy
import numpy as np


# ============================================================
# COMMON RESULT FUNCTION
# ============================================================

def calculate_results(
    algorithm,
    rewards,
    delays,
    energies,
    reliabilities,
    successes,
    actions,
    invalid_count
):

    if len(rewards) == 0:
        raise ValueError("No tasks were evaluated.")

    total_reward = float(np.sum(rewards))

    return {
        "algorithm": algorithm,

        # Total reward for the complete episode
        "average_reward": total_reward,
        "total_reward": total_reward,

        "average_task_reliability": float(
            np.mean(reliabilities)
        ),

        "minimum_reliability": float(
            np.min(reliabilities)
        ),

        "maximum_reliability": float(
            np.max(reliabilities)
        ),

        "average_delay": float(np.mean(delays)),

        "average_energy": float(np.mean(energies)),

        "total_energy": float(np.sum(energies)),

        "success_rate": float(
            np.mean(successes) * 100
        ),

        "local_tasks": int(actions.count(0)),

        "mec_server_1_tasks": int(actions.count(1)),

        "mec_server_2_tasks": int(actions.count(2)),

        "mec_server_3_tasks": int(actions.count(3)),

        "invalid_actions": int(invalid_count)
    }


# ============================================================
# COMMON EPISODE RUNNER
# ============================================================

def run_episode(env, algorithm, action_selector):

    env.reset()

    rewards = []
    delays = []
    energies = []
    reliabilities = []
    successes = []
    actions = []

    invalid_count = 0

    terminated = False
    truncated = False

    while not (terminated or truncated):

        action = action_selector(env)

        observation, reward, terminated, truncated, info = (
            env.step(action)
        )

        rewards.append(reward)
        delays.append(info["delay"])
        energies.append(info["energy"])
        reliabilities.append(info["reliability"])
        successes.append(info["success"])

        actions.append(action)

        # Count actual invalid MEC actions
        if info.get("invalid_action", False):
            invalid_count += 1

    return calculate_results(
        algorithm,
        rewards,
        delays,
        energies,
        reliabilities,
        successes,
        actions,
        invalid_count
    )


# ============================================================
# GREEDY BASELINE
# ============================================================

class GreedyBaseline:

    def __init__(self, env):
        self.env = env

    def select_action(self):

        best_action = 0
        best_reward = float("-inf")

        for action in range(self.env.action_space.n):

            temp_env = copy.deepcopy(self.env)

            _, reward, _, _, _ = temp_env.step(action)

            if reward > best_reward:
                best_reward = reward
                best_action = action

        return best_action


def run_greedy_episode(env):

    greedy = GreedyBaseline(env)

    return run_episode(
        env,
        "Greedy",
        lambda current_env: greedy.select_action()
    )


# ============================================================
# HEFT BASELINE
# ============================================================

class HEFTBaseline:

    """
    Simplified HEFT-inspired earliest-finish-time heuristic.

    Selects the feasible execution option with minimum
    estimated completion time.
    """

    def __init__(self, env):
        self.env = env

    def select_action(self):

        task = self.env.tasks.iloc[self.env.current_step]

        data_size = float(task["data_size_bits"])
        cpu_cycles = float(task["cpu_cycles"])

        # Local execution time
        local_time = (
            cpu_cycles / self.env.local_cpu
        )

        best_action = 0
        best_finish_time = local_time

        # Get current vehicle connectivity
        _, distances, connectivity = (
            self.env._get_vehicle_information()
        )

        for server_index in range(self.env.num_servers):

            # Check MEC connectivity
            if not connectivity[server_index]:
                continue

            # Check available CPU
            available_cpu = (
                self.env.server_capacities[server_index]
            )

            if available_cpu < self.env.min_server_cpu:
                continue

            allocated_cpu = (
                available_cpu *
                self.env.cpu_allocation_fraction
            )

            if allocated_cpu <= 0:
                continue

            transmission_time = (
                data_size / self.env.transmission_rate
            )

            execution_time = (
                cpu_cycles / allocated_cpu
            )

            finish_time = (
                transmission_time + execution_time
            )

            if finish_time < best_finish_time:

                best_finish_time = finish_time
                best_action = server_index + 1

        return best_action


def run_heft_episode(env):

    heft = HEFTBaseline(env)

    return run_episode(
        env,
        "HEFT",
        lambda current_env: heft.select_action()
    )


# ============================================================
# FFY BASELINE
# ============================================================

def select_ffy_action(env):

    """
    Project-defined Feasibility-First Yield heuristic.

    Priority:
    1. Successful execution
    2. Minimum delay
    3. Minimum energy
    4. Maximum reliability
    """

    candidate_results = []

    for action in range(env.action_space.n):

        temp_env = copy.deepcopy(env)

        _, _, _, _, info = temp_env.step(action)

        success = bool(info["success"])
        delay = float(info["delay"])
        energy = float(info["energy"])
        reliability = float(info["reliability"])

        score = (
            not success,
            delay,
            energy,
            -reliability
        )

        candidate_results.append(
            (score, action)
        )

    candidate_results.sort(
        key=lambda item: item[0]
    )

    return candidate_results[0][1]


def run_ffy_episode(env):

    return run_episode(
        env,
        "FFY",
        select_ffy_action
    )


# ============================================================
# RELIABLE OFFLOADING BASELINE
# ============================================================

def select_reliable_action(env):

    """
    Project-defined reliability-aware heuristic.

    Priority:
    1. Maximum task reliability
    2. Successful execution
    3. Minimum delay
    4. Minimum energy
    """

    candidate_results = []

    for action in range(env.action_space.n):

        temp_env = copy.deepcopy(env)

        _, _, _, _, info = temp_env.step(action)

        reliability = float(info["reliability"])
        success = bool(info["success"])
        delay = float(info["delay"])
        energy = float(info["energy"])

        score = (
            -reliability,
            not success,
            delay,
            energy
        )

        candidate_results.append(
            (score, action)
        )

    candidate_results.sort(
        key=lambda item: item[0]
    )

    return candidate_results[0][1]


def run_reliable_episode(env):

    return run_episode(
        env,
        "Reliable Offloading",
        select_reliable_action
    )