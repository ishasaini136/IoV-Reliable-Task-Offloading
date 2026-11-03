
import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces

from environment.mathematical_model import (
    calculate_transmission_delay,
    calculate_execution_delay,
    calculate_transmission_energy,
    calculate_local_energy,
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
        local_power=0.2,
        server_cpu=10e9,
        cpu_allocation_fraction=0.20,
        min_server_cpu=1e8,
        gamma=0.1,
        execution_error_rate=0.01,
        server_failure_probability=0.05,
        energy_scale=1.0,
        w_r=None,
        w_t=None,
        w_e=None,
        max_steps=None,
    ):

        super().__init__()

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
            raise ValueError("Missing task dataset columns.")

        task_values = self.tasks[required_columns].to_numpy(dtype=float)

        if not np.isfinite(task_values).all():
            raise ValueError("Task dataset contains invalid values.")

        if (self.tasks["data_size_bits"] < 0).any():
            raise ValueError("Invalid data size.")

        if (self.tasks["cpu_cycles"] < 0).any():
            raise ValueError("Invalid CPU cycles.")

        if (self.tasks["deadline"] <= 0).any():
            raise ValueError("Invalid deadline.")

        if (self.tasks["vulnerability"] < 0).any():
            raise ValueError("Invalid vulnerability.")

        if num_servers < 1:
            raise ValueError("At least one MEC server is required.")

        if not 0 < cpu_allocation_fraction <= 1:
            raise ValueError("Invalid CPU allocation fraction.")

        if energy_scale <= 0:
            raise ValueError("Energy scale must be positive.")

        if local_power < 0:
            raise ValueError("Local power cannot be negative.")

        if None in (w_r, w_t, w_e):
            raise ValueError("Provide all objective weights.")

        weights = np.array([w_r, w_t, w_e], dtype=float)

        if not np.isfinite(weights).all():
            raise ValueError("Weights must be finite.")

        if (weights < 0).any() or not np.isclose(weights.sum(), 1.0):
            raise ValueError("Weights must be non-negative and sum to 1.")

        self.w_r = float(w_r)
        self.w_t = float(w_t)
        self.w_e = float(w_e)

        self.num_tasks = len(self.tasks)
        self.num_servers = num_servers
        self.num_vehicles = num_vehicles

        self.transmission_rate = transmission_rate
        self.transmission_power = transmission_power

        self.local_cpu = local_cpu
        self.local_power = local_power

        self.server_cpu = server_cpu
        self.cpu_allocation_fraction = cpu_allocation_fraction
        self.min_server_cpu = min_server_cpu

        self.gamma = gamma
        self.execution_error_rate = execution_error_rate
        self.server_failure_probability = server_failure_probability

        self.energy_scale = energy_scale

        if max_steps is not None and max_steps <= 0:
            raise ValueError("max_steps must be positive.")

        self.max_steps = min(
            max_steps if max_steps is not None else self.num_tasks,
            self.num_tasks
        )

        self.action_space = spaces.Discrete(num_servers + 1)

        obs_size = 6 + num_servers

        self.observation_space = spaces.Box(
            low=0,
            high=np.inf,
            shape=(obs_size,),
            dtype=np.float32
        )

        self.reset()

    # --------------------------------------------------
    # OBSERVATION
    # --------------------------------------------------

    def _get_observation(self):

        task = self.tasks.iloc[self.current_step]

        observation = [
            task["data_size_bits"],
            task["cpu_cycles"],
            task["deadline"],
            task["vulnerability"],
            self.transmission_rate,
            self.local_cpu,
            *self.server_capacities.tolist()
        ]

        return np.array(observation, dtype=np.float32)

    # --------------------------------------------------
    # RESET
    # --------------------------------------------------

    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        self.current_step = 0

        self.total_delay = 0.0
        self.total_energy = 0.0

        self.total_normalized_delay = 0.0
        self.total_normalized_energy = 0.0

        self.task_reliabilities = []

        self.average_task_reliability = 0.0

        self.server_capacities = np.full(
            self.num_servers,
            self.server_cpu,
            dtype=float
        )

        return self._get_observation(), {}

    # --------------------------------------------------
    # STEP
    # --------------------------------------------------

    def step(self, action):

        if self.current_step >= self.max_steps:
            raise RuntimeError("Episode ended. Call reset().")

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

        # ----------------------------------------------
        # LOCAL EXECUTION
        # ----------------------------------------------

        if action == 0:

            delay = calculate_execution_delay(
                cpu_cycles,
                self.local_cpu
            )

            energy = calculate_local_energy(
                cpu_cycles,
                self.local_cpu,
                self.local_power
            )

            execution_reliability = calculate_execution_reliability(
                cpu_cycles,
                self.local_cpu,
                vulnerability,
                self.execution_error_rate
            )

            reliability = execution_reliability

            success = delay <= deadline

        # ----------------------------------------------
        # MEC EXECUTION
        # ----------------------------------------------

        else:

            server_index = action - 1

            available_cpu = self.server_capacities[server_index]

            if available_cpu < self.min_server_cpu:

                delay = deadline
                energy = 0.0
                reliability = 0.0
                success = False

            else:

                allocated_cpu = (
                    available_cpu * self.cpu_allocation_fraction
                )

                # Reserve CPU resources
                self.server_capacities[server_index] -= allocated_cpu

                transmission_delay = calculate_transmission_delay(
                    data_size,
                    self.transmission_rate
                )

                execution_delay = calculate_execution_delay(
                    cpu_cycles,
                    allocated_cpu
                )

                delay = transmission_delay + execution_delay

                energy = calculate_transmission_energy(
                    data_size,
                    self.transmission_rate,
                    self.transmission_power
                )

                r_trans = calculate_transmission_reliability(
                    transmission_delay,
                    self.gamma
                )

                r_exec = calculate_execution_reliability(
                    cpu_cycles,
                    allocated_cpu,
                    vulnerability,
                    self.execution_error_rate
                )

                r_server = calculate_server_reliability(
                    self.server_failure_probability
                )

                reliability = calculate_task_reliability(
                    r_trans,
                    r_exec,
                    r_server
                )

                success = delay <= deadline

                # Release CPU after task execution
                self.server_capacities[server_index] += allocated_cpu

        # ----------------------------------------------
        # NORMALIZE DELAY AND ENERGY
        # ----------------------------------------------

        normalized_delay = delay / deadline

        normalized_energy = energy / self.energy_scale

        self.total_delay += delay
        self.total_energy += energy

        self.total_normalized_delay += normalized_delay
        self.total_normalized_energy += normalized_energy

        # ----------------------------------------------
        # AVERAGE TASK RELIABILITY
        # ----------------------------------------------

        self.task_reliabilities.append(reliability)

        previous_average_reliability = self.average_task_reliability

        self.average_task_reliability = (
            np.mean(self.task_reliabilities)
        )

        reliability_change = (
            self.average_task_reliability
            - previous_average_reliability
        )

        # ----------------------------------------------
        # REWARD
        # ----------------------------------------------

        reward = (
            self.w_r * reliability
            - self.w_t * normalized_delay
            - self.w_e * normalized_energy
        )

        # ----------------------------------------------
        # UPDATE STEP
        # ----------------------------------------------

        self.current_step += 1

        terminated = self.current_step >= self.num_tasks

        truncated = (
            self.current_step >= self.max_steps
            and not terminated
        )

        if terminated:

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

            "average_task_reliability": self.average_task_reliability,

            # Kept for compatibility with existing train.py
            "system_reliability": self.average_task_reliability,

            "reliability_change": reliability_change,

            "normalized_delay": normalized_delay,
            "normalized_energy": normalized_energy,

            "success": success,
            "execution_action": int(action),

            "total_delay": self.total_delay,
            "total_energy": self.total_energy,

            "total_normalized_delay": self.total_normalized_delay,
            "total_normalized_energy": self.total_normalized_energy,
        }

        return (
            next_observation,
            float(reward),
            terminated,
            truncated,
            info
        )
