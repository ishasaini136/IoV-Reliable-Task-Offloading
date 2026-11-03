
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
    calculate_system_reliability,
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
        w_r=None,
        w_t=None,
        w_e=None,
        max_steps=None,
    ):

        super().__init__()

        # Load task dataset
        self.tasks = pd.read_csv(dataset_path)

        required_columns = [
            "data_size_bits",
            "cpu_cycles",
            "deadline",
            "vulnerability"
        ]

        if self.tasks.empty:
            raise ValueError("Task dataset cannot be empty.")

        if not all(col in self.tasks.columns for col in required_columns):
            raise ValueError("Task dataset is missing required columns.")

        if not np.isfinite(
            self.tasks[required_columns].to_numpy(dtype=float)
        ).all():
            raise ValueError("Task dataset contains invalid values.")

        if (self.tasks["data_size_bits"] < 0).any():
            raise ValueError("Data size cannot be negative.")

        if (self.tasks["cpu_cycles"] < 0).any():
            raise ValueError("CPU cycles cannot be negative.")

        if (self.tasks["deadline"] <= 0).any():
            raise ValueError("Task deadlines must be positive.")

        if (self.tasks["vulnerability"] < 0).any():
            raise ValueError("Vulnerability cannot be negative.")

        if num_servers < 1:
            raise ValueError("At least one MEC server is required.")

        if not 0 < cpu_allocation_fraction <= 1:
            raise ValueError("CPU allocation fraction must be in (0, 1].")

        # Validate objective weights
        if None in (w_r, w_t, w_e):
            raise ValueError(
                "Please provide the actual objective weights w_r, w_t and w_e."
            )

        weights = np.array([w_r, w_t, w_e], dtype=float)

        if not np.isfinite(weights).all():
            raise ValueError("Objective weights must be finite.")

        if (weights < 0).any():
            raise ValueError("Objective weights cannot be negative.")

        if not np.isclose(np.sum(weights), 1.0):
            raise ValueError("Objective weights must sum to 1.")

        self.w_r = float(w_r)
        self.w_t = float(w_t)
        self.w_e = float(w_e)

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

        # Episode length
        if max_steps is not None and max_steps <= 0:
            raise ValueError("max_steps must be positive.")

        self.max_steps = min(
            max_steps if max_steps is not None else self.num_tasks,
            self.num_tasks
        )

        # Action:
        # 0 = Local execution
        # 1...M = MEC server selection

        self.action_space = spaces.Discrete(num_servers + 1)

        # Observation:
        # 6 task/network features + one feature per MEC server

        obs_size = 6 + num_servers

        self.observation_space = spaces.Box(
            low=0,
            high=np.inf,
            shape=(obs_size,),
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

    # --------------------------------------------------------
    # GET CURRENT OBSERVATION
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # RESET ENVIRONMENT
    # --------------------------------------------------------

    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        self.current_step = 0

        self.total_delay = 0.0
        self.total_energy = 0.0
        self.task_reliabilities = []

        self.server_capacities = np.full(
            self.num_servers,
            self.server_cpu,
            dtype=float
        )

        observation = self._get_observation()

        return observation, {}

    # --------------------------------------------------------
    # STEP ENVIRONMENT
    # --------------------------------------------------------

    def step(self, action):

        if self.current_step >= self.max_steps:
            raise RuntimeError("Episode has ended. Call reset().")

        if not self.action_space.contains(action):
            raise ValueError("Invalid action.")

        task = self.tasks.iloc[self.current_step]

        data_size = float(task["data_size_bits"])
        cpu_cycles = float(task["cpu_cycles"])
        deadline = float(task["deadline"])
        vulnerability = float(task["vulnerability"])

        delay = 0.0
        energy = 0.0
        reliability = 0.0

        success = False

        # ----------------------------------------------------
        # ACTION 0: LOCAL EXECUTION
        # ----------------------------------------------------

        if action == 0:

            delay = calculate_execution_delay(
                cpu_cycles,
                self.local_cpu
            )

            # Temporary assumptions:
            # Local energy and reliability models are not yet specified.

            energy = 0.0
            reliability = 1.0

            success = delay <= deadline

        # ----------------------------------------------------
        # ACTION 1...M: MEC SERVER SELECTION
        # ----------------------------------------------------

        else:

            server_index = action - 1

            available_cpu = self.server_capacities[server_index]

            if available_cpu < self.min_server_cpu:

                # Server cannot execute the task.

                delay = deadline
                energy = 0.0
                reliability = 0.0

                success = False

            else:

                # Allocate CPU resources

                allocated_cpu = (
                    available_cpu * self.cpu_allocation_fraction
                )

                # Update remaining server capacity

                self.server_capacities[server_index] -= allocated_cpu

                # Transmission delay

                transmission_delay = calculate_transmission_delay(
                    data_size,
                    self.transmission_rate
                )

                # Execution delay

                execution_delay = calculate_execution_delay(
                    cpu_cycles,
                    allocated_cpu
                )

                delay = transmission_delay + execution_delay

                # Transmission energy

                energy = calculate_transmission_energy(
                    data_size,
                    self.transmission_rate,
                    self.transmission_power
                )

                # Transmission reliability

                r_trans = calculate_transmission_reliability(
                    transmission_delay,
                    self.gamma
                )

                # Execution reliability

                r_exec = calculate_execution_reliability(
                    cpu_cycles,
                    allocated_cpu,
                    vulnerability,
                    self.server_failure_rate
                )

                # Server reliability

                r_server = calculate_server_reliability(
                    self.server_failure_probability
                )

                # Combined task reliability

                reliability = calculate_task_reliability(
                    r_trans,
                    r_exec,
                    r_server
                )

                success = delay <= deadline

        # ----------------------------------------------------
        # UPDATE METRICS
        # ----------------------------------------------------

        self.total_delay += delay
        self.total_energy += energy

        # ----------------------------------------------------
        # WEIGHTED OBJECTIVE REWARD
        # ----------------------------------------------------

        # System reliability before processing this task

        previous_system_reliability = (
            calculate_system_reliability(self.task_reliabilities)
            if self.task_reliabilities
            else 1.0
        )

        # Add current task reliability

        self.task_reliabilities.append(reliability)

        # System reliability after processing this task

        current_system_reliability = calculate_system_reliability(
            self.task_reliabilities
        )

        # Change in system reliability

        reliability_change = (
            current_system_reliability
            - previous_system_reliability
        )

        # Reward based on the weighted objective

        reward = (
            self.w_r * reliability_change
            - self.w_t * delay
            - self.w_e * energy
        )

        # ----------------------------------------------------
        # UPDATE STEP
        # ----------------------------------------------------

        self.current_step += 1

        terminated = self.current_step >= self.num_tasks

        truncated = (
            self.current_step >= self.max_steps
            and not terminated
        )

        if terminated or truncated:

            next_observation = np.zeros(
                self.observation_space.shape,
                dtype=np.float32
            )

        else:

            next_observation = self._get_observation()

        info = {
            "delay": delay,
            "energy": energy,
            "reliability": reliability,
            "system_reliability": current_system_reliability,
            "success": success,
            "execution_action": int(action),
            "total_delay": self.total_delay,
            "total_energy": self.total_energy,
        }

        return (
            next_observation,
            float(reward),
            terminated,
            truncated,
            info
        )
