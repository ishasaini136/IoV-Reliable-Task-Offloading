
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

    metadata = {"render_modes": []}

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

        # ----------------------------------------------------
        # Load dataset
        # ----------------------------------------------------

        self.tasks = pd.read_csv(dataset_path)

        required_columns = [
            "data_size_bits",
            "cpu_cycles",
            "deadline",
            "vulnerability",
        ]

        for column in required_columns:
            if column not in self.tasks.columns:
                raise ValueError(
                    f"Missing required dataset column: {column}"
                )

        if self.tasks.empty:
            raise ValueError("Task dataset is empty.")

        if not np.isfinite(
            self.tasks[required_columns].to_numpy(dtype=float)
        ).all():
            raise ValueError("Task dataset contains invalid values.")

        if (self.tasks["data_size_bits"] < 0).any():
            raise ValueError("Task data size cannot be negative.")

        if (self.tasks["cpu_cycles"] < 0).any():
            raise ValueError("CPU cycles cannot be negative.")

        if (self.tasks["deadline"] <= 0).any():
            raise ValueError("Task deadlines must be positive.")

        if (self.tasks["vulnerability"] < 0).any():
            raise ValueError("Vulnerability cannot be negative.")

        # ----------------------------------------------------
        # Environment parameters
        # ----------------------------------------------------

        if num_servers <= 0:
            raise ValueError("Number of servers must be positive.")

        if server_cpu <= 0 or local_cpu <= 0:
            raise ValueError("CPU capacities must be positive.")

        if not 0 < cpu_allocation_fraction <= 1:
            raise ValueError(
                "CPU allocation fraction must be between 0 and 1."
            )

        if min_server_cpu < 0:
            raise ValueError("Minimum server CPU cannot be negative.")

        self.num_tasks = len(self.tasks)
        self.num_servers = num_servers
        self.num_vehicles = num_vehicles

        self.transmission_rate = transmission_rate
        self.transmission_power = transmission_power
        self.local_cpu = local_cpu
        self.server_cpu = server_cpu
        self.cpu_allocation_fraction = cpu_allocation_fraction
        self.min_server_cpu = min_server_cpu

        self.gamma = gamma
        self.server_failure_rate = server_failure_rate
        self.server_failure_probability = server_failure_probability

        self.max_steps = (
            self.num_tasks if max_steps is None else int(max_steps)
        )

        if self.max_steps <= 0:
            raise ValueError("max_steps must be positive.")

        # ----------------------------------------------------
        # Action space
        #
        # 0       = Local execution
        # 1 to M  = MEC server selection
        # ----------------------------------------------------

        self.action_space = spaces.Discrete(self.num_servers + 1)

        # ----------------------------------------------------
        # Observation normalization
        # ----------------------------------------------------

        self.max_data_size = max(
            float(self.tasks["data_size_bits"].max()), 1.0
        )

        self.max_cpu_cycles = max(
            float(self.tasks["cpu_cycles"].max()), 1.0
        )

        self.max_deadline = max(
            float(self.tasks["deadline"].max()), 1.0
        )

        self.max_vulnerability = max(
            float(self.tasks["vulnerability"].max()), 1.0
        )

        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(6 + self.num_servers,),
            dtype=np.float32,
        )

        # ----------------------------------------------------
        # Episode metrics
        # ----------------------------------------------------

        self.current_step = 0

        self.total_delay = 0.0
        self.total_energy = 0.0
        self.task_reliabilities = []

        self.server_capacities = np.full(
            self.num_servers,
            self.server_cpu,
            dtype=float,
        )

        self.reset()

    # ========================================================
    # Get normalized observation
    # ========================================================

    def _get_observation(self):

        task = self.tasks.iloc[self.current_step]

        observation = [
            float(task["data_size_bits"]) / self.max_data_size,
            float(task["cpu_cycles"]) / self.max_cpu_cycles,
            float(task["deadline"]) / self.max_deadline,
            float(task["vulnerability"]) / self.max_vulnerability,
            self.transmission_rate / max(self.transmission_rate, 1.0),
            self.local_cpu / max(self.local_cpu, 1.0),
        ]

        # Normalize MEC server capacities
        server_features = (
            self.server_capacities / self.server_cpu
        ).tolist()

        observation.extend(server_features)

        observation = np.clip(
            observation, 0.0, 1.0
        )

        return np.asarray(observation, dtype=np.float32)

    # ========================================================
    # Reset environment
    # ========================================================

    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        self.current_step = 0

        self.total_delay = 0.0
        self.total_energy = 0.0
        self.task_reliabilities = []

        # Restore all MEC server capacities
        self.server_capacities = np.full(
            self.num_servers,
            self.server_cpu,
            dtype=float,
        )

        observation = self._get_observation()

        return observation, {}

    # ========================================================
    # Execute one environment step
    # ========================================================

    def step(self, action):

        if self.current_step >= self.num_tasks:
            raise RuntimeError(
                "Episode has ended. Call reset()."
            )

        if self.current_step >= self.max_steps:
            raise RuntimeError(
                "Maximum steps reached. Call reset()."
            )

        # Validate action
        if not np.isscalar(action):
            raise ValueError("Action must be a scalar integer.")

        action_int = int(action)

        if action_int != action:
            raise ValueError("Action must be an integer.")

        if not self.action_space.contains(action_int):
            raise ValueError("Invalid action selected.")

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
        # ACTION 0: Local execution
        # ----------------------------------------------------

        if action_int == 0:

            delay = calculate_execution_delay(
                cpu_cycles,
                self.local_cpu,
            )

            # Local energy model is not yet specified
            # in the supplied mathematical formulation.
            energy = 0.0

            # Local reliability model also needs confirmation.
            reliability = 1.0

        # ----------------------------------------------------
        # ACTION 1...M: MEC offloading
        # ----------------------------------------------------

        else:

            server_index = action_int - 1

            available_cpu = self.server_capacities[
                server_index
            ]

            # ------------------------------------------------
            # Check server CPU availability
            # ------------------------------------------------

            if available_cpu < self.min_server_cpu:

                # Server cannot execute this task.
                # Do not call execution calculations with CPU=0.

                delay = 2.0 * deadline
                energy = 0.0
                reliability = 0.0
                success = False

            else:

                # --------------------------------------------
                # Allocate CPU to task
                # --------------------------------------------

                allocated_cpu = (
                    available_cpu * self.cpu_allocation_fraction
                )

                # Safety check
                if allocated_cpu <= 0:

                    delay = 2.0 * deadline
                    energy = 0.0
                    reliability = 0.0
                    success = False

                else:

                    # Update remaining server capacity
                    self.server_capacities[server_index] -= (
                        allocated_cpu
                    )

                    # ----------------------------------------
                    # Transmission delay
                    # ----------------------------------------

                    transmission_delay = (
                        calculate_transmission_delay(
                            data_size,
                            self.transmission_rate,
                        )
                    )

                    # ----------------------------------------
                    # Execution delay
                    # ----------------------------------------

                    execution_delay = (
                        calculate_execution_delay(
                            cpu_cycles,
                            allocated_cpu,
                        )
                    )

                    delay = (
                        transmission_delay + execution_delay
                    )

                    # ----------------------------------------
                    # Transmission energy
                    # ----------------------------------------

                    energy = calculate_transmission_energy(
                        data_size,
                        self.transmission_rate,
                        self.transmission_power,
                    )

                    # ----------------------------------------
                    # Transmission reliability
                    # ----------------------------------------

                    r_trans = (
                        calculate_transmission_reliability(
                            transmission_delay,
                            self.gamma,
                        )
                    )

                    # ----------------------------------------
                    # Execution reliability
                    # ----------------------------------------

                    r_exec = (
                        calculate_execution_reliability(
                            cpu_cycles,
                            allocated_cpu,
                            vulnerability,
                            self.server_failure_rate,
                        )
                    )

                    # ----------------------------------------
                    # Server reliability
                    # ----------------------------------------

                    r_server = calculate_server_reliability(
                        self.server_failure_probability
                    )

                    # ----------------------------------------
                    # Combined task reliability
                    # ----------------------------------------

                    reliability = calculate_task_reliability(
                        r_trans,
                        r_exec,
                        r_server,
                    )

        # ----------------------------------------------------
        # Deadline check
        # ----------------------------------------------------

        success = (
            success or delay <= deadline
        )

        # ----------------------------------------------------
        # Update metrics
        # ----------------------------------------------------

        self.total_delay += delay
        self.total_energy += energy

        self.task_reliabilities.append(reliability)

        # ----------------------------------------------------
        # Reward calculation
        # ----------------------------------------------------

        reward = reliability - (delay / deadline)

        if not success:
            reward -= 1.0

        # ----------------------------------------------------
        # Move to next task
        # ----------------------------------------------------

        self.current_step += 1

        terminated = (
            self.current_step >= self.num_tasks
        )

        truncated = (
            self.current_step >= self.max_steps
            and not terminated
        )

        # ----------------------------------------------------
        # Next observation
        # ----------------------------------------------------

        if terminated or truncated:

            next_observation = np.zeros(
                self.observation_space.shape,
                dtype=np.float32,
            )

        else:

            next_observation = self._get_observation()

        # ----------------------------------------------------
        # Additional information
        # ----------------------------------------------------

        info = {
            "delay": float(delay),
            "energy": float(energy),
            "reliability": float(reliability),
            "success": bool(success),
            "execution_action": action_int,
            "total_delay": float(self.total_delay),
            "total_energy": float(self.total_energy),
        }

        return (
            next_observation,
            float(reward),
            terminated,
            truncated,
            info,
        )
