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
    calculate_system_reliability,
    calculate_objective,
)


class IoVOffloadingEnv(gym.Env):

    metadata = {"render_modes": []}

    def __init__(
        self,
        dataset_path="data/tasks.csv",
        mobility_path="simulation/results/vehicle_mobility.csv",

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

        communication_range=3000.0,

        mec_locations=None,

        network_width=13708.0,
        network_height=8209.55,
        max_vehicle_speed=35.03,

        w_r=None,
        w_t=None,
        w_e=None,

        max_steps=None,
    ):

        super().__init__()

        # ========================================
        # LOAD TASK DATASET
        # ========================================

        self.tasks = pd.read_csv(dataset_path)

        required_columns = [
            "data_size_bits",
            "cpu_cycles",
            "deadline",
            "vulnerability"
        ]

        if self.tasks.empty:
            raise ValueError("Task dataset cannot be empty.")

        if not all(
            col in self.tasks.columns
            for col in required_columns
        ):
            raise ValueError("Missing required task columns.")

        task_values = self.tasks[
            required_columns
        ].to_numpy(dtype=float)

        if not np.isfinite(task_values).all():
            raise ValueError("Invalid task dataset values.")

        if (self.tasks["data_size_bits"] < 0).any():
            raise ValueError("Invalid data size.")

        if (self.tasks["cpu_cycles"] < 0).any():
            raise ValueError("Invalid CPU cycles.")

        if (self.tasks["deadline"] <= 0).any():
            raise ValueError("Invalid deadline.")

        if (self.tasks["vulnerability"] < 0).any():
            raise ValueError("Invalid vulnerability.")

        # ========================================
        # LOAD SUMO MOBILITY DATA
        # ========================================

        self.mobility = pd.read_csv(mobility_path)

        mobility_columns = [
            "time",
            "vehicle_id",
            "x",
            "y",
            "speed"
        ]

        if not all(
            col in self.mobility.columns
            for col in mobility_columns
        ):
            raise ValueError("Missing SUMO mobility columns.")

        if self.mobility.empty:
            raise ValueError("Mobility dataset cannot be empty.")

        mobility_values = self.mobility[
            mobility_columns
        ].copy()

        for col in ["time", "x", "y", "speed"]:

            mobility_values[col] = pd.to_numeric(
                mobility_values[col],
                errors="coerce"
            )

        if not np.isfinite(
            mobility_values[
                ["time", "x", "y", "speed"]
            ].to_numpy()
        ).all():

            raise ValueError("Invalid SUMO mobility values.")

        if (mobility_values["speed"] < 0).any():
            raise ValueError("Vehicle speed cannot be negative.")

        if (mobility_values["time"] < 0).any():
            raise ValueError("Invalid simulation time.")

        self.mobility = mobility_values.sort_values(
            ["time", "vehicle_id"]
        ).reset_index(drop=True)

        # ========================================
        # VALIDATE PARAMETERS
        # ========================================

        if num_servers < 1:
            raise ValueError("At least one MEC server is required.")

        if num_vehicles < 1:
            raise ValueError("Invalid number of vehicles.")

        if transmission_rate <= 0 or transmission_power < 0:
            raise ValueError("Invalid transmission parameters.")

        if local_cpu <= 0 or server_cpu <= 0:
            raise ValueError("Invalid CPU capacities.")

        if local_power < 0:
            raise ValueError("Invalid local power.")

        if not 0 < cpu_allocation_fraction <= 1:
            raise ValueError("Invalid CPU allocation fraction.")

        if min_server_cpu < 0:
            raise ValueError("Invalid minimum server CPU.")

        if gamma < 0 or execution_error_rate < 0:
            raise ValueError("Invalid reliability parameters.")

        if not 0 <= server_failure_probability <= 1:
            raise ValueError("Invalid server failure probability.")

        if energy_scale <= 0:
            raise ValueError("Invalid energy scale.")

        if communication_range <= 0:
            raise ValueError("Invalid communication range.")

        if network_width <= 0 or network_height <= 0:
            raise ValueError("Invalid network dimensions.")

        if max_vehicle_speed <= 0:
            raise ValueError("Invalid maximum vehicle speed.")

        if None in (w_r, w_t, w_e):
            raise ValueError("Provide all objective weights.")

        weights = np.array(
            [w_r, w_t, w_e],
            dtype=float
        )

        if not np.isfinite(weights).all():
            raise ValueError("Weights must be finite.")

        if (
            (weights < 0).any()
            or not np.isclose(weights.sum(), 1.0)
        ):
            raise ValueError("Weights must sum to 1.")

        # ========================================
        # STORE PARAMETERS
        # ========================================

        self.w_r = float(w_r)
        self.w_t = float(w_t)
        self.w_e = float(w_e)

        self.num_tasks = len(self.tasks)
        self.num_servers = int(num_servers)
        self.num_vehicles = int(num_vehicles)

        self.transmission_rate = float(transmission_rate)
        self.transmission_power = float(transmission_power)

        self.local_cpu = float(local_cpu)
        self.local_power = float(local_power)

        self.server_cpu = float(server_cpu)

        self.cpu_allocation_fraction = float(
            cpu_allocation_fraction
        )

        self.min_server_cpu = float(min_server_cpu)

        self.gamma = float(gamma)
        self.execution_error_rate = float(
            execution_error_rate
        )

        self.server_failure_probability = float(
            server_failure_probability
        )

        self.energy_scale = float(energy_scale)

        self.communication_range = float(
            communication_range
        )

        self.network_width = float(network_width)
        self.network_height = float(network_height)

        self.max_vehicle_speed = float(max_vehicle_speed)

        self.max_distance = np.sqrt(
            self.network_width ** 2
            + self.network_height ** 2
        )

        # ========================================
        # MEC SERVER LOCATIONS
        # ========================================

        if mec_locations is None:

            mec_locations = [
                (3287.93, 3474.46),
                (5650.23, 3576.60),
                (6938.50, 4130.13)
            ]

        if len(mec_locations) != self.num_servers:

            raise ValueError(
                "Number of MEC locations must equal num_servers."
            )

        self.mec_locations = np.asarray(
            mec_locations,
            dtype=float
        )

        if not np.isfinite(self.mec_locations).all():
            raise ValueError("Invalid MEC coordinates.")

        # ========================================
        # TASK-TO-VEHICLE MAPPING
        # ========================================

        selected_indices = np.linspace(
            0,
            len(self.mobility) - 1,
            self.num_tasks,
            dtype=int
        )

        self.task_mobility = (
            self.mobility.iloc[selected_indices]
            .reset_index(drop=True)
        )

        # ========================================
        # ACTION SPACE
        # ========================================

        # 0 = Local
        # 1 = MEC 1
        # 2 = MEC 2
        # 3 = MEC 3

        self.action_space = spaces.Discrete(
            self.num_servers + 1
        )

        # ========================================
        # OBSERVATION NORMALIZATION
        # ========================================

        self.max_data_size = max(
            float(self.tasks["data_size_bits"].max()),
            1.0
        )

        self.max_cpu_cycles = max(
            float(self.tasks["cpu_cycles"].max()),
            1.0
        )

        self.max_deadline = max(
            float(self.tasks["deadline"].max()),
            1.0
        )

        self.max_vulnerability = max(
            float(self.tasks["vulnerability"].max()),
            1.0
        )

        # Observation:
        #
        # 4 task features
        # 2 local/transmission delay features
        # 3 mobility features
        # 3 server capacity features
        # 3 distance features
        # 3 connectivity features
        #
        # Total = 18

        observation_size = (
            4 + 2 + 3
            + self.num_servers
            + self.num_servers
            + self.num_servers
        )

        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(observation_size,),
            dtype=np.float32
        )

        if max_steps is not None and max_steps <= 0:
            raise ValueError("max_steps must be positive.")

        self.max_steps = min(
            int(max_steps)
            if max_steps is not None
            else self.num_tasks,
            self.num_tasks
        )

        self.reset()

    # ========================================
    # VEHICLE INFORMATION
    # ========================================

    def _get_vehicle_information(self):

        vehicle = self.task_mobility.iloc[
            self.current_step
        ]

        vehicle_x = float(vehicle["x"])
        vehicle_y = float(vehicle["y"])
        vehicle_speed = float(vehicle["speed"])

        distances = np.sqrt(
            (self.mec_locations[:, 0] - vehicle_x) ** 2
            +
            (self.mec_locations[:, 1] - vehicle_y) ** 2
        )

        connectivity = (
            distances <= self.communication_range
        )

        return vehicle, distances, connectivity

    # ========================================
    # OBSERVATION
    # ========================================

    def _get_observation(self):

        task = self.tasks.iloc[self.current_step]

        vehicle, distances, connectivity = (
            self._get_vehicle_information()
        )

        data_size = float(task["data_size_bits"])
        cpu_cycles = float(task["cpu_cycles"])
        deadline = float(task["deadline"])

        # Local execution delay relative to deadline
        local_delay = calculate_execution_delay(
            cpu_cycles,
            self.local_cpu
        )

        local_delay_ratio = (
            local_delay / deadline
        )

        # Transmission delay relative to deadline
        transmission_delay = calculate_transmission_delay(
            data_size,
            self.transmission_rate
        )

        transmission_delay_ratio = (
            transmission_delay / deadline
        )

        observation = [

            # Task features
            data_size / self.max_data_size,

            cpu_cycles / self.max_cpu_cycles,

            deadline / self.max_deadline,

            float(task["vulnerability"])
            / self.max_vulnerability,

            # Meaningful delay features
            local_delay_ratio / (1.0 + local_delay_ratio),

            transmission_delay_ratio
            / (1.0 + transmission_delay_ratio),

            # Vehicle mobility features
            float(vehicle["x"]) / self.network_width,

            float(vehicle["y"]) / self.network_height,

            float(vehicle["speed"]) / self.max_vehicle_speed,
        ]

        # MEC CPU availability.
        # CPU is released after every sequential task.

        server_features = (
            self.server_capacities / self.server_cpu
        ).tolist()

        observation.extend(server_features)

        # Vehicle-to-MEC distances

        distance_features = (
            distances / self.max_distance
        ).tolist()

        observation.extend(distance_features)

        # Connectivity

        connectivity_features = (
            connectivity.astype(float)
        ).tolist()

        observation.extend(connectivity_features)

        observation = np.clip(
            observation,
            0.0,
            1.0
        )

        return np.asarray(
            observation,
            dtype=np.float32
        )

    # ========================================
    # RESET
    # ========================================

    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        self.current_step = 0

        self.total_delay = 0.0
        self.total_energy = 0.0

        self.total_normalized_delay = 0.0
        self.total_normalized_energy = 0.0

        self.task_reliabilities = []

        self.average_task_reliability = 0.0

        self.system_reliability = 1.0

        self.successful_tasks = 0

        self.invalid_actions = 0

        # Sequential execution model:
        # Each task gets the configured CPU allocation.
        # Completed tasks release their allocation.

        self.server_capacities = np.full(
            self.num_servers,
            self.server_cpu,
            dtype=float
        )

        observation = self._get_observation()

        return observation, {}

    # ========================================
    # STEP
    # ========================================

    def step(self, action):

        if self.current_step >= self.max_steps:
            raise RuntimeError(
                "Episode ended. Call reset()."
            )

        if not np.isscalar(action):
            raise ValueError("Action must be scalar.")

        action_int = int(action)

        if action_int != action:
            raise ValueError("Action must be integer.")

        if not self.action_space.contains(action_int):
            raise ValueError("Invalid action.")

        task = self.tasks.iloc[self.current_step]

        vehicle, distances, connectivity = (
            self._get_vehicle_information()
        )

        data_size = float(task["data_size_bits"])
        cpu_cycles = float(task["cpu_cycles"])
        deadline = float(task["deadline"])
        vulnerability = float(task["vulnerability"])

        delay = 0.0
        energy = 0.0
        reliability = 0.0

        success = False
        invalid_action = False

        # ========================================
        # LOCAL EXECUTION
        # ========================================

        if action_int == 0:

            delay = calculate_execution_delay(
                cpu_cycles,
                self.local_cpu
            )

            energy = calculate_local_energy(
                cpu_cycles,
                self.local_cpu,
                self.local_power
            )

            reliability = calculate_execution_reliability(
                cpu_cycles,
                self.local_cpu,
                vulnerability,
                self.execution_error_rate
            )

            success = delay <= deadline

        # ========================================
        # MEC EXECUTION
        # ========================================

        else:

            server_index = action_int - 1

            available_cpu = self.server_capacities[
                server_index
            ]

            # Check connectivity

            if not connectivity[server_index]:

                invalid_action = True

            else:

                # CPU allocation for this task.
                # It is released after task completion.

                allocated_cpu = (
                    available_cpu
                    * self.cpu_allocation_fraction
                )

                if allocated_cpu < self.min_server_cpu:

                    invalid_action = True

                else:

                    # Transmission delay

                    transmission_delay = (
                        calculate_transmission_delay(
                            data_size,
                            self.transmission_rate
                        )
                    )

                    # MEC execution delay

                    execution_delay = (
                        calculate_execution_delay(
                            cpu_cycles,
                            allocated_cpu
                        )
                    )

                    delay = (
                        transmission_delay
                        + execution_delay
                    )

                    # Device-side transmission energy

                    energy = calculate_transmission_energy(
                        data_size,
                        self.transmission_rate,
                        self.transmission_power
                    )

                    # Transmission reliability

                    r_trans = (
                        calculate_transmission_reliability(
                            transmission_delay,
                            self.gamma
                        )
                    )

                    # Execution reliability

                    r_exec = (
                        calculate_execution_reliability(
                            cpu_cycles,
                            allocated_cpu,
                            vulnerability,
                            self.execution_error_rate
                        )
                    )

                    # Server reliability

                    r_server = calculate_server_reliability(
                        self.server_failure_probability
                    )

                    # Overall MEC task reliability

                    reliability = calculate_task_reliability(
                        r_trans,
                        r_exec,
                        r_server
                    )

                    success = delay <= deadline

        # ========================================
        # INVALID MEC ACTION
        # ========================================

        if invalid_action:

            delay = 2.0 * deadline

            energy = 0.0

            reliability = 0.0

            success = False

            self.invalid_actions += 1

        # ========================================
        # UPDATE METRICS
        # ========================================

        self.total_delay += delay

        self.total_energy += energy

        self.task_reliabilities.append(
            reliability
        )

        if success:
            self.successful_tasks += 1

        self.total_normalized_delay += (
            delay / deadline
        )

        self.total_normalized_energy += (
            energy / self.energy_scale
        )

        processed_tasks = len(
            self.task_reliabilities
        )

        self.average_task_reliability = float(
            np.mean(self.task_reliabilities)
        )

        # Product-based reliability is retained
        # as a separate all-tasks system metric.

        self.system_reliability = (
            calculate_system_reliability(
                self.task_reliabilities
            )
        )

        normalized_delay = (
            self.total_normalized_delay
            / processed_tasks
        )

        normalized_energy = (
            self.total_normalized_energy
            / processed_tasks
        )

        # ========================================
        # PER-TASK REWARD
        # ========================================

        # Reward directly evaluates the current task.
        # Positive reliability contribution.
        # Negative normalized delay and energy costs.

        reward = calculate_objective(
            reliability,
            delay / deadline,
            energy / self.energy_scale,
            self.w_r,
            self.w_t,
            self.w_e
        )

        # Running objective for reporting

        current_objective = calculate_objective(
            self.average_task_reliability,
            normalized_delay,
            normalized_energy,
            self.w_r,
            self.w_t,
            self.w_e
        )

        # ========================================
        # NEXT TASK
        # ========================================

        self.current_step += 1

        terminated = (
            self.current_step >= self.num_tasks
        )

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

        # ========================================
        # INFO
        # ========================================

        info = {

            "delay": float(delay),

            "energy": float(energy),

            "reliability": float(reliability),

            "success": bool(success),

            "execution_action": action_int,

            "invalid_action": bool(invalid_action),

            "vehicle_id": str(vehicle["vehicle_id"]),

            "simulation_time": float(vehicle["time"]),

            "vehicle_x": float(vehicle["x"]),

            "vehicle_y": float(vehicle["y"]),

            "vehicle_speed": float(vehicle["speed"]),

            "mec_distances": distances.tolist(),

            "mec_connectivity": connectivity.tolist(),

            "total_delay": float(self.total_delay),

            "total_energy": float(self.total_energy),

            "average_task_reliability": float(
                self.average_task_reliability
            ),

            "system_reliability": float(
                self.system_reliability
            ),

            "deadline_success_rate": float(
                self.successful_tasks / processed_tasks
            ),

            "invalid_action_count": int(
                self.invalid_actions
            ),

            "normalized_delay": float(
                normalized_delay
            ),

            "normalized_energy": float(
                normalized_energy
            ),

            "objective_value": float(
                current_objective
            )
        }

        return (
            next_observation,
            float(reward),
            terminated,
            truncated,
            info
        )