import copy
import inspect
import random
from pathlib import Path

import numpy as np
import pandas as pd

from environment.offloading_env import IoVOffloadingEnv


# ---------------------------------------------------------
# PATHS AND EXPERIMENT SETTINGS
# ---------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent
TASKS_PATH = PROJECT_DIR / "data" / "tasks.csv"
MOBILITY_PATH = PROJECT_DIR / "simulation" / "results" / "vehicle_mobility.csv"
OUTPUT_PATH = PROJECT_DIR / "results" / "controlled_policy_comparison_with_hybrid.csv"

W_R = 0.50
W_T = 0.25
W_E = 0.25
NUM_SERVERS = 3
COMMUNICATION_RANGE = 3000
RANDOM_SEED = 42


def create_environment():
    """
    Build the environment using only constructor arguments that actually
    exist in the current offloading_env.py. This avoids guessing the exact
    mobility-path parameter spelling.
    """
    signature = inspect.signature(IoVOffloadingEnv)
    parameters = signature.parameters
    kwargs = {}

    # Objective weights are required by the current environment.
    for name, value in (("w_r", W_R), ("w_t", W_T), ("w_e", W_E)):
        if name in parameters:
            kwargs[name] = value

    # Pass the mobility CSV using whichever supported parameter name exists.
    mobility_names = (
        "mobility_path",
        "mobility_file",
        "mobility_file_path",
        "mobility_data_path",
        "mobility_csv",
        "mobility_csv_path",
    )
    mobility_parameter = next(
        (name for name in mobility_names if name in parameters), None
    )
    if mobility_parameter is not None:
        kwargs[mobility_parameter] = str(MOBILITY_PATH)

    if "num_servers" in parameters:
        kwargs["num_servers"] = NUM_SERVERS
    if "communication_range" in parameters:
        kwargs["communication_range"] = COMMUNICATION_RANGE

    # Fail clearly if a required constructor parameter remains unknown.
    required_missing = [
        name
        for name, parameter in parameters.items()
        if name != "self"
        and parameter.default is inspect.Parameter.empty
        and parameter.kind
        not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        and name not in kwargs
    ]
    if required_missing:
        raise TypeError(
            "Environment constructor has additional required parameter(s): "
            + ", ".join(required_missing)
            + ". Check IoVOffloadingEnv.__init__."
        )

    env = IoVOffloadingEnv(**kwargs)

    # Confirm the environment is using the expected task file if the class
    # exposes a task-path attribute. The environment's default task path
    # should be data/tasks.csv.
    return env


def unpack_step(step_result):
    """Support both Gymnasium (5 values) and older Gym (4 values) APIs."""
    if len(step_result) == 5:
        obs, reward, terminated, truncated, info = step_result
        done = bool(terminated or truncated)
    elif len(step_result) == 4:
        obs, reward, done, info = step_result
        done = bool(done)
    else:
        raise RuntimeError(
            f"Unexpected env.step() return length: {len(step_result)}"
        )
    return obs, float(reward), done, info


def metric(info, possible_names):
    for name in possible_names:
        if name in info:
            return info[name]
    return None


def choose_action(policy_name, observation, rng):
    # Observation layout in the corrected environment:
    # last 3 values are connectivity flags for MEC servers 1, 2, and 3.
    connectivity = np.asarray(observation[-NUM_SERVERS:], dtype=float)
    available_servers = [
        index + 1
        for index, connected in enumerate(connectivity)
        if connected > 0.5
    ]

    if policy_name == "Always Local":
        return 0

    if policy_name == "Feasible MEC":
        if not available_servers:
            return 0
        # The observation's three values immediately before connectivity
        # are normalized distances to the three MEC servers.
        distances = np.asarray(observation[-2 * NUM_SERVERS:-NUM_SERVERS])
        return min(available_servers, key=lambda action: distances[action - 1])

    if policy_name == "Random Feasible":
        # Local is always a valid option; only connected MEC actions are added.
        return rng.choice([0] + available_servers)

    raise ValueError(f"Unknown policy: {policy_name}")



def choose_hybrid_action(env, observation):
    """Choose the feasible action with the highest one-step reward."""
    connectivity = np.asarray(observation[-NUM_SERVERS:], dtype=float)
    candidates = [0] + [
        index + 1
        for index, connected in enumerate(connectivity)
        if connected > 0.5
    ]

    best_action = 0
    best_reward = -float("inf")

    for action in candidates:
        # Evaluate on an independent copy so the real environment is unchanged.
        trial_env = copy.deepcopy(env)
        _, trial_reward, _, _ = unpack_step(trial_env.step(int(action)))
        if trial_reward > best_reward:
            best_reward = trial_reward
            best_action = action

    return best_action

def evaluate_policy(policy_name):
    env = create_environment()
    rng = random.Random(RANDOM_SEED)

    reset_result = env.reset(seed=RANDOM_SEED)
    observation = reset_result[0] if isinstance(reset_result, tuple) else reset_result

    rewards = []
    delays = []
    energies = []
    reliabilities = []
    successes = []
    invalid_actions = 0
    local_tasks = 0
    mec_tasks = 0
    mec_server_counts = {1: 0, 2: 0, 3: 0}
    task_count = 0

    while True:
        if policy_name == "Hybrid Greedy":
            action = choose_hybrid_action(env, observation)
        else:
            action = choose_action(policy_name, observation, rng)

        if action == 0:
            local_tasks += 1
        else:
            mec_tasks += 1
            mec_server_counts[action] += 1

        observation, reward, done, info = unpack_step(env.step(int(action)))
        info = info or {}

        rewards.append(reward)

        delay = metric(info, ("delay", "task_delay", "completion_delay"))
        energy = metric(info, ("energy", "task_energy", "device_energy"))
        reliability = metric(
            info, ("reliability", "task_reliability", "average_task_reliability")
        )
        success = metric(info, ("success", "task_success", "is_success"))
        invalid = metric(info, ("invalid_action", "is_invalid_action"))

        # Do not silently produce misleading averages if info keys differ.
        missing = [
            label
            for label, value in (
                ("delay", delay),
                ("energy", energy),
                ("reliability", reliability),
                ("success", success),
            )
            if value is None
        ]
        if missing:
            env.close()
            raise KeyError(
                f"{policy_name}: info dictionary is missing {missing}. "
                f"Available keys: {list(info.keys())}"
            )

        delays.append(float(delay))
        energies.append(float(energy))
        reliabilities.append(float(reliability))
        successes.append(float(bool(success)))
        invalid_actions += int(bool(invalid))
        task_count += 1

        if done:
            break

    env.close()

    result = {
        "policy": policy_name,
        "tasks_evaluated": task_count,
        "average_reward": float(np.mean(rewards)) if rewards else 0.0,
        "total_reward": float(np.sum(rewards)) if rewards else 0.0,
        "average_reliability": float(np.mean(reliabilities)),
        "average_delay": float(np.mean(delays)),
        "average_energy": float(np.mean(energies)),
        "success_rate_percent": 100.0 * float(np.mean(successes)),
        "local_tasks": local_tasks,
        "mec_tasks": mec_tasks,
        "mec_server_1_tasks": mec_server_counts[1],
        "mec_server_2_tasks": mec_server_counts[2],
        "mec_server_3_tasks": mec_server_counts[3],
        "invalid_actions": invalid_actions,
    }

    print(
        f"{policy_name}: tasks={task_count}, "
        f"reliability={result['average_reliability']:.6f}, "
        f"delay={result['average_delay']:.6f}, "
        f"energy={result['average_energy']:.6f}, "
        f"success={result['success_rate_percent']:.2f}%, "
        f"local={local_tasks}, MEC={mec_tasks}, "
        f"invalid={invalid_actions}"
    )
    return result


def main():
    if not TASKS_PATH.exists():
        raise FileNotFoundError(f"Tasks file not found: {TASKS_PATH}")
    if not MOBILITY_PATH.exists():
        raise FileNotFoundError(f"Mobility file not found: {MOBILITY_PATH}")

    tasks = pd.read_csv(TASKS_PATH)
    mobility = pd.read_csv(MOBILITY_PATH)

    expected_task_columns = {
        "task_id", "data_size_bits", "cpu_cycles", "deadline", "vulnerability"
    }
    expected_mobility_columns = {
        "time", "vehicle_id", "x", "y", "speed", "edge_id"
    }

    if not expected_task_columns.issubset(tasks.columns):
        raise ValueError(
            f"Unexpected tasks.csv columns: {list(tasks.columns)}"
        )
    if not expected_mobility_columns.issubset(mobility.columns):
        raise ValueError(
            f"Unexpected vehicle_mobility.csv columns: {list(mobility.columns)}"
        )

    print(f"Tasks loaded: {len(tasks)}")
    print(f"Mobility records loaded: {len(mobility)}")
    print("Starting controlled evaluation...\n")

    policies = (
        "Always Local",
        "Feasible MEC",
        "Random Feasible",
        "Hybrid Greedy",
    )
    results = [evaluate_policy(policy) for policy in policies]

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_PATH, index=False)

    print("\n===== CONTROLLED EVALUATION SUMMARY =====")
    print(results_df.to_string(index=False))
    print(f"\nSaved results to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
