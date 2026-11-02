
# ============================================================
# IoV RELIABLE TASK OFFLOADING
# Common Reinforcement Learning Environment
# ============================================================

import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces

from environment.mathematical_model import (
    calculate_transmission_delay,
    calculate_execution_delay,
    calculate_transmission_energy,
    calculate_transmission_reliability,
    calculate_execution_reliability,
    calculate_server_reliability,
    calculate_task_reliability,
)


class IoVOffloadingEnv(gym.Env):

    def __init__(
        self,
        dataset_path="data/tasks.csv",
        num_servers=3,
        num_vehicles=100,
        transmission_rate=10e6,
        transmission_power=0.5,
        local_cpu=1e9,
        server_cpu=10e9,
        cpu_allocation_fraction=0.20,
        min_server_cpu=1e8,
        gamma=0.1,
        server_failure_rate=0.01,
        server_failure_probability=0.05,
        max_steps=None,
    ):

        super().__init__()

        # Load task dataset
        self.tasks = pd.read_csv(dataset_path)

        self.num_tasks = len(self.tasks)
        self.num_servers = num_servers
        self.num_vehicles = num_vehicles

        # Network parameters
        self.transmission_rate = transmission_rate
        self.transmission_power = transmission_power
        self.local_cpu = local_cpu
        self.server_cpu = server_cpu
        self.cpu_allocation_fraction = cpu_allocation_fraction
        self.min_server_cpu = min_server_cpu

        self.gamma = gamma
        self.server_failure_rate = server_failure_rate
        self.server_failure_probability = server_failure_probability

        self.max_steps = max_steps or self.num_tasks

        # Action:
        # 0 = Local execution
        # 1...M = MEC server selection
        self.action_space = spaces.Discrete(num_servers + 1)

        # State:
        # [data size, CPU cycles, deadline, vulnerability,
        #  transmission rate, local CPU,
        #  available MEC server 1 CPU,
        #  available MEC server 2 CPU]
        #
        # This initial observation design supports at most
        # two MEC server capacity features. We will generalize
        # it in the next implementation stage.

        self.observation_space = spaces.Box(
            low=0,
            high=np.inf,
            shape=(9,),
            dtype=np.float32
        )

        self.current_step = 0
        self.total_delay = 0.0
        self.total_energy = 0.0
        self.task_reliabilities = []

        self.server_capacities = np.full(
            num_servers, server_cpu, dtype=float
        )

        self.reset()

    def _get_observation(self):

        task = self.tasks.iloc[self.current_step]

        server_features = self.server_capacities.tolist()

        observation = [
            task["data_size_bits"],
            task["cpu_cycles"],
            task["deadline"],
            task["vulnerability"],
            self.transmission_rate,
            self.local_cpu,
            *server_features
        ]

        return np.array(observation, dtype=np.float32)

    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        self.current_step = 0
        self.total_delay = 0.0
        self.total_energy = 0.0
        self.task_reliabilities = []

        self.server_capacities = np.full(
            self.num_servers, self.server_cpu, dtype=float
        )

        observation = self._get_observation()

        return observation, {}

    def step(self, action):

        if self.current_step >= self.max_steps:
            raise RuntimeError("Episode has ended. Call reset().")

        task = self.tasks.iloc[self.current_step]

        data_size = float(task["data_size_bits"])
        cpu_cycles = float(task["cpu_cycles"])
        deadline = float(task["deadline"])
        vulnerability = float(task["vulnerability"])

        delay = 0.0
        energy = 0.0
        reliability = 0.0

        success = False

        if action == 0:

            # Local execution
            delay = calculate_execution_delay(
                cpu_cycles, self.local_cpu
            )

            # Local energy model is not yet specified
            # in the supplied mathematical formulation.
            energy = 0.0

            # Local reliability model also needs confirmation.
            reliability = 1.0

        else:

            server_index = action - 1
            
            # Check whether the selected server has sufficient CPU
            available_cpu = self.server_capacities[server_index]

            if available_cpu < self.min_server_cpu:
                allocated_cpu = 0.0
                delay = float("inf")
                energy = 0.0
                reliability = 0.0
                success = False

            else:
                # Allocate a fraction of available CPU
                allocated_cpu = (
                    available_cpu * self.cpu_allocation_fraction
                )

                # Update remaining server capacity
                self.server_capacities[server_index] -= allocated_cpu
            # Transmission delay
            transmission_delay = calculate_transmission_delay(
                data_size, self.transmission_rate
            )

            # Execution delay
            execution_delay = calculate_execution_delay(
                cpu_cycles, allocated_cpu
            )

            delay = transmission_delay + execution_delay

            # Transmission energy
            energy = calculate_transmission_energy(
                data_size,
                self.transmission_rate,
                self.transmission_power
            )

            # Reliability calculations
            r_trans = calculate_transmission_reliability(
                transmission_delay, self.gamma
            )

            r_exec = calculate_execution_reliability(
                cpu_cycles,
                allocated_cpu,
                vulnerability,
                self.server_failure_rate
            )

            r_server = calculate_server_reliability(
                self.server_failure_probability
            )

            reliability = calculate_task_reliability(
                r_trans, r_exec, r_server
            )

        # Deadline check
        success = delay <= deadline

        # Record metrics
        self.total_delay += delay
        self.total_energy += energy
        self.task_reliabilities.append(reliability)

        # Initial reward for testing the environment.
        # We will align it with the system-level objective
        # and normalize units before RL training.
        reward = reliability - (delay / deadline)

        if not success:
            reward -= 1.0

        self.current_step += 1

        terminated = self.current_step >= self.num_tasks
        truncated = self.current_step >= self.max_steps and not terminated

        if terminated or truncated:
            next_observation = np.zeros(
                self.observation_space.shape, dtype=np.float32
            )
        else:
            next_observation = self._get_observation()

        info = {
            "delay": delay,
            "energy": energy,
            "reliability": reliability,
            "success": success,
            "execution_action": int(action),
        }

        return (
            next_observation,
            float(reward),
            terminated,
            truncated,
            info,
        )
