
# ============================================================
# IoV RELIABLE TASK OFFLOADING
# Mathematical Model - Delay Calculations
# ============================================================


def calculate_transmission_delay(data_size, transmission_rate):
    """
    Calculate the time required to transmit a task
    from a vehicle to an MEC server.

    Formula:
        T_trans = D_i / r_i

    data_size: Task data size (bits)
    transmission_rate: Transmission rate (bits/second)
    """

    if data_size < 0 or transmission_rate <= 0:
        raise ValueError("Invalid data size or transmission rate.")

    return data_size / transmission_rate


def calculate_execution_delay(cpu_cycles, allocated_cpu):
    """
    Calculate the time required by an MEC server
    to execute an offloaded computational task.

    Formula:
        T_exec = C_i / f_ij

    cpu_cycles: Required CPU cycles
    allocated_cpu: Computing resource allocated by MEC server
                   (cycles/second)
    """

    if cpu_cycles < 0 or allocated_cpu <= 0:
        raise ValueError("Invalid CPU cycles or allocated CPU.")

    return cpu_cycles / allocated_cpu


def calculate_offloading_delay(data_size, transmission_rate,
                               cpu_cycles, allocated_cpu):
    """
    Calculate total offloading delay.

    Formula:
        T_off = T_trans + T_exec
    """

    transmission_delay = calculate_transmission_delay(
        data_size, transmission_rate
    )

    execution_delay = calculate_execution_delay(
        cpu_cycles, allocated_cpu
    )

    return transmission_delay + execution_delay


def calculate_transmission_energy(data_size, transmission_rate,
                                  transmission_power):
    """
    Calculate energy consumed while transmitting
    a task from a vehicle to an MEC server.

    Formula:
        E_trans = P_i * T_trans
                = P_i * D_i / r_i

    data_size: Task data size (bits)
    transmission_rate: Transmission rate (bits/second)
    transmission_power: Vehicle transmission power (watts)

    Returns:
        Transmission energy (joules)
    """

    if data_size < 0 or transmission_rate <= 0 or transmission_power < 0:
        raise ValueError("Invalid transmission parameters.")

    transmission_delay = calculate_transmission_delay(
        data_size, transmission_rate
    )

    return transmission_power * transmission_delay


import math


def calculate_transmission_reliability(transmission_delay, gamma):
    """
    Calculate transmission reliability.

    Formula:
        R_trans = exp(-gamma * T_trans)
    """

    if transmission_delay < 0 or gamma < 0:
        raise ValueError("Delay and gamma must be non-negative.")

    return math.exp(-gamma * transmission_delay)


def calculate_execution_reliability(cpu_cycles, allocated_cpu,
                                    vulnerability, server_failure_rate):
    """
    Calculate MEC execution reliability.

    Formula:
        R_exec = exp(-lambda_j(f_ij) * V_i * (C_i / f_ij))
    """

    if cpu_cycles < 0 or allocated_cpu <= 0:
        raise ValueError("Invalid CPU parameters.")

    if vulnerability < 0 or server_failure_rate < 0:
        raise ValueError("Vulnerability and failure rate must be non-negative.")

    execution_delay = calculate_execution_delay(
        cpu_cycles, allocated_cpu
    )

    return math.exp(
        -server_failure_rate * vulnerability * execution_delay
    )


def calculate_server_reliability(server_failure_probability):
    """
    Calculate MEC server availability.

    Formula:
        R_server = 1 - P_failure
    """

    if not 0 <= server_failure_probability <= 1:
        raise ValueError("Failure probability must be between 0 and 1.")

    return 1 - server_failure_probability


def calculate_task_reliability(transmission_reliability,
                               execution_reliability,
                               server_reliability):
    """
    Calculate combined reliability of an offloaded task.

    Formula:
        R_i = R_trans * R_exec * R_server
    """

    reliability_values = (
        transmission_reliability,
        execution_reliability,
        server_reliability
    )

    if any(not 0 <= value <= 1 for value in reliability_values):
        raise ValueError("Each reliability value must be between 0 and 1.")

    return (
        transmission_reliability
        * execution_reliability
        * server_reliability
    )


def calculate_system_reliability(task_reliabilities):
    """
    Calculate system reliability across all tasks.

    Formula:
        R_sys = product of individual task reliabilities

    task_reliabilities: List of individual task reliability values
    """

    if not task_reliabilities:
        raise ValueError("Task reliability list cannot be empty.")

    if any(not 0 <= r <= 1 for r in task_reliabilities):
        raise ValueError("Reliability values must be between 0 and 1.")

    system_reliability = 1.0

    for reliability in task_reliabilities:
        system_reliability *= reliability

    return system_reliability


def calculate_objective(system_reliability, total_delay,
                        total_energy, w_r, w_t, w_e):
    """
    Calculate the weighted optimization objective.

    Formula:
        Objective = w_r * R_sys
                    - w_t * T_total
                    - w_e * E_total
    """

    if not 0 <= system_reliability <= 1:
        raise ValueError("System reliability must be between 0 and 1.")

    if total_delay < 0 or total_energy < 0:
        raise ValueError("Delay and energy cannot be negative.")

    weights = (w_r, w_t, w_e)

    if any(w < 0 for w in weights):
        raise ValueError("Weights cannot be negative.")

    if not abs(sum(weights) - 1.0) < 1e-9:
        raise ValueError("Objective weights must sum to 1.")

    return (
        w_r * system_reliability
        - w_t * total_delay
        - w_e * total_energy
    )
