
import math


# 1. TRANSMISSION DELAY

def calculate_transmission_delay(data_size, transmission_rate):

    if not math.isfinite(data_size) or not math.isfinite(transmission_rate):
        raise ValueError("Inputs must be finite.")

    if data_size < 0 or transmission_rate <= 0:
        raise ValueError("Invalid transmission parameters.")

    return data_size / transmission_rate


# 2. EXECUTION DELAY

def calculate_execution_delay(cpu_cycles, allocated_cpu):

    if not math.isfinite(cpu_cycles) or not math.isfinite(allocated_cpu):
        raise ValueError("Inputs must be finite.")

    if cpu_cycles < 0 or allocated_cpu <= 0:
        raise ValueError("Invalid CPU parameters.")

    return cpu_cycles / allocated_cpu


# 3. OFFLOADING DELAY

def calculate_offloading_delay(
    data_size, transmission_rate, cpu_cycles, allocated_cpu
):

    transmission_delay = calculate_transmission_delay(
        data_size, transmission_rate
    )

    execution_delay = calculate_execution_delay(
        cpu_cycles, allocated_cpu
    )

    return transmission_delay + execution_delay


# 4. TRANSMISSION ENERGY

def calculate_transmission_energy(
    data_size, transmission_rate, transmission_power
):

    if transmission_power < 0:
        raise ValueError("Transmission power cannot be negative.")

    transmission_delay = calculate_transmission_delay(
        data_size, transmission_rate
    )

    return transmission_power * transmission_delay


# 5. LOCAL EXECUTION ENERGY

def calculate_local_energy(cpu_cycles, local_cpu, local_power):

    if local_power < 0:
        raise ValueError("Local power cannot be negative.")

    execution_delay = calculate_execution_delay(
        cpu_cycles, local_cpu
    )

    return local_power * execution_delay


# 6. TRANSMISSION RELIABILITY

def calculate_transmission_reliability(transmission_delay, gamma):

    if transmission_delay < 0 or gamma < 0:
        raise ValueError("Invalid reliability parameters.")

    return math.exp(-gamma * transmission_delay)


# 7. EXECUTION RELIABILITY

def calculate_execution_reliability(
    cpu_cycles, allocated_cpu, vulnerability, execution_error_rate
):

    if cpu_cycles < 0 or allocated_cpu <= 0:
        raise ValueError("Invalid CPU parameters.")

    if vulnerability < 0 or execution_error_rate < 0:
        raise ValueError("Invalid reliability parameters.")

    execution_delay = calculate_execution_delay(
        cpu_cycles, allocated_cpu
    )

    return math.exp(
        -execution_error_rate * vulnerability * execution_delay
    )


# 8. SERVER RELIABILITY

def calculate_server_reliability(server_failure_probability):

    if not 0 <= server_failure_probability <= 1:
        raise ValueError("Invalid server failure probability.")

    return 1 - server_failure_probability


# 9. TASK RELIABILITY

def calculate_task_reliability(
    transmission_reliability,
    execution_reliability,
    server_reliability
):

    values = (
        transmission_reliability,
        execution_reliability,
        server_reliability
    )

    if any(not math.isfinite(x) or not 0 <= x <= 1 for x in values):
        raise ValueError("Reliability values must be between 0 and 1.")

    return (
        transmission_reliability
        * execution_reliability
        * server_reliability
    )


# 10. SYSTEM RELIABILITY

def calculate_system_reliability(task_reliabilities):

    if len(task_reliabilities) == 0:
        return 1.0

    if any(not math.isfinite(r) or not 0 <= r <= 1
           for r in task_reliabilities):
        raise ValueError("Invalid task reliability.")

    system_reliability = 1.0

    for reliability in task_reliabilities:
        system_reliability *= reliability

    return system_reliability


# 11. NORMALIZED OBJECTIVE

def calculate_objective(
    system_reliability,
    total_normalized_delay,
    total_normalized_energy,
    w_r,
    w_t,
    w_e
):

    weights = (w_r, w_t, w_e)

    if any(w < 0 or not math.isfinite(w) for w in weights):
        raise ValueError("Invalid objective weights.")

    if not math.isclose(sum(weights), 1.0):
        raise ValueError("Weights must sum to 1.")

    return (
        w_r * system_reliability
        - w_t * total_normalized_delay
        - w_e * total_normalized_energy
    )
