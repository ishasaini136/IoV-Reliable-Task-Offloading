# ============================================================
# IoV RELIABLE TASK OFFLOADING
# Mathematical Model
# ============================================================

import math


# ------------------------------------------------------------
# 1. TRANSMISSION DELAY
# ------------------------------------------------------------

def calculate_transmission_delay(data_size, transmission_rate):
    """
    T_trans = D_i / r_i

    data_size: Task data size (bits)
    transmission_rate: Transmission rate (bits/second)
    """

    if not math.isfinite(data_size) or not math.isfinite(transmission_rate):
        raise ValueError("Inputs must be finite numbers.")

    if data_size < 0 or transmission_rate <= 0:
        raise ValueError("Invalid data size or transmission rate.")

    return data_size / transmission_rate


# ------------------------------------------------------------
# 2. EXECUTION DELAY
# ------------------------------------------------------------

def calculate_execution_delay(cpu_cycles, allocated_cpu):
    """
    T_exec = C_i / f_ij

    cpu_cycles: Required CPU cycles
    allocated_cpu: Allocated CPU frequency (cycles/second)
    """

    if not math.isfinite(cpu_cycles) or not math.isfinite(allocated_cpu):
        raise ValueError("Inputs must be finite numbers.")

    if cpu_cycles < 0 or allocated_cpu <= 0:
        raise ValueError("Invalid CPU cycles or allocated CPU.")

    return cpu_cycles / allocated_cpu


# ------------------------------------------------------------
# 3. TOTAL OFFLOADING DELAY
# ------------------------------------------------------------

def calculate_offloading_delay(data_size, transmission_rate,
                               cpu_cycles, allocated_cpu):
    """
    T_off = T_trans + T_exec
    """

    transmission_delay = calculate_transmission_delay(
        data_size, transmission_rate
    )

    execution_delay = calculate_execution_delay(
        cpu_cycles, allocated_cpu
    )

    return transmission_delay + execution_delay


# ------------------------------------------------------------
# 4. TRANSMISSION ENERGY
# ------------------------------------------------------------

def calculate_transmission_energy(data_size, transmission_rate,
                                  transmission_power):
    """
    E_trans = P_i * D_i / r_i

    transmission_power: Watts
    Returns energy in Joules.
    """

    if not all(math.isfinite(x) for x in
               (data_size, transmission_rate, transmission_power)):
        raise ValueError("Inputs must be finite numbers.")

    if data_size < 0 or transmission_rate <= 0 or transmission_power < 0:
        raise ValueError("Invalid transmission parameters.")

    transmission_delay = calculate_transmission_delay(
        data_size, transmission_rate
    )

    return transmission_power * transmission_delay


# ------------------------------------------------------------
# 5. TRANSMISSION RELIABILITY
# ------------------------------------------------------------

def calculate_transmission_reliability(transmission_delay, gamma):
    """
    R_trans = exp(-gamma * T_trans)
    """

    if not math.isfinite(transmission_delay) or not math.isfinite(gamma):
        raise ValueError("Inputs must be finite numbers.")

    if transmission_delay < 0 or gamma < 0:
        raise ValueError("Delay and gamma must be non-negative.")

    return math.exp(-gamma * transmission_delay)


# ------------------------------------------------------------
# 6. EXECUTION RELIABILITY
# ------------------------------------------------------------

def calculate_execution_reliability(cpu_cycles, allocated_cpu,
                                    vulnerability, server_failure_rate):
    """
    R_exec = exp(-lambda_j * V_i * T_exec)
    """

    values = (cpu_cycles, allocated_cpu,
              vulnerability, server_failure_rate)

    if not all(math.isfinite(x) for x in values):
        raise ValueError("Inputs must be finite numbers.")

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


# ------------------------------------------------------------
# 7. SERVER RELIABILITY
# ------------------------------------------------------------

def calculate_server_reliability(server_failure_probability):
    """
    R_server = 1 - P_failure
    """

    if not math.isfinite(server_failure_probability):
        raise ValueError("Failure probability must be finite.")

    if not 0 <= server_failure_probability <= 1:
        raise ValueError("Failure probability must be between 0 and 1.")

    return 1 - server_failure_probability


# ------------------------------------------------------------
# 8. TASK RELIABILITY
# ------------------------------------------------------------

def calculate_task_reliability(transmission_reliability,
                               execution_reliability,
                               server_reliability):
    """
    R_i = R_trans * R_exec * R_server
    """

    reliability_values = (
        transmission_reliability,
        execution_reliability,
        server_reliability
    )

    if not all(math.isfinite(x) for x in reliability_values):
        raise ValueError("Reliability values must be finite.")

    if any(not 0 <= value <= 1 for value in reliability_values):
        raise ValueError("Each reliability value must be between 0 and 1.")

    return (
        transmission_reliability
        * execution_reliability
        * server_reliability
    )


# ------------------------------------------------------------
# 9. SYSTEM RELIABILITY
# ------------------------------------------------------------

def calculate_system_reliability(task_reliabilities):
    """
    R_sys = Product of individual task reliabilities.

    Assumes independent task failures and that all tasks
    must succeed.
    """

    if len(task_reliabilities) == 0:
        raise ValueError("Task reliability list cannot be empty.")

    if not all(math.isfinite(r) for r in task_reliabilities):
        raise ValueError("Reliability values must be finite.")

    if any(not 0 <= r <= 1 for r in task_reliabilities):
        raise ValueError("Reliability values must be between 0 and 1.")

    system_reliability = 1.0

    for reliability in task_reliabilities:
        system_reliability *= reliability

    return system_reliability


# ------------------------------------------------------------
# 10. WEIGHTED OBJECTIVE FUNCTION
# ------------------------------------------------------------

def calculate_objective(system_reliability, total_delay,
                        total_energy, w_r, w_t, w_e):
    """
    Objective = w_r * R_sys - w_t * T_total - w_e * E_total

    Note: Delay and energy should be normalized before
    using this function if their scales are very different.
    """

    values = (
        system_reliability, total_delay,
        total_energy, w_r, w_t, w_e
    )

    if not all(math.isfinite(x) for x in values):
        raise ValueError("Objective inputs must be finite numbers.")

    if not 0 <= system_reliability <= 1:
        raise ValueError("System reliability must be between 0 and 1.")

    if total_delay < 0 or total_energy < 0:
        raise ValueError("Delay and energy cannot be negative.")

    weights = (w_r, w_t, w_e)

    if any(w < 0 for w in weights):
        raise ValueError("Weights cannot be negative.")

    if not math.isclose(sum(weights), 1.0, abs_tol=1e-9):
        raise ValueError("Objective weights must sum to 1.")

    return (
        w_r * system_reliability
        - w_t * total_delay
        - w_e * total_energy
    )