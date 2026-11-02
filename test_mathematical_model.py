
from environment.mathematical_model import (
    calculate_transmission_delay,
    calculate_execution_delay,
    calculate_offloading_delay
)

# Sample task parameters
data_size = 10_000_000
transmission_rate = 10_000_000

cpu_cycles = 1_000_000_000
allocated_cpu = 2_000_000_000

# Calculate individual delays
transmission = calculate_transmission_delay(
    data_size, transmission_rate
)

execution = calculate_execution_delay(
    cpu_cycles, allocated_cpu
)

total = calculate_offloading_delay(
    data_size, transmission_rate,
    cpu_cycles, allocated_cpu
)

print("Transmission Delay:", transmission, "seconds")
print("Execution Delay:", execution, "seconds")
print("Total Offloading Delay:", total, "seconds")

from environment.mathematical_model import calculate_transmission_energy

transmission_power = 0.5

energy = calculate_transmission_energy(
    data_size, transmission_rate, transmission_power
)

print("Transmission Energy:", energy, "joules")


from environment.mathematical_model import (
    calculate_transmission_reliability,
    calculate_execution_reliability,
    calculate_server_reliability,
    calculate_task_reliability
)

gamma = 0.1
vulnerability = 0.5
server_failure_rate = 0.02
server_failure_probability = 0.1

r_trans = calculate_transmission_reliability(
    transmission, gamma
)

r_exec = calculate_execution_reliability(
    cpu_cycles, allocated_cpu,
    vulnerability, server_failure_rate
)

r_server = calculate_server_reliability(
    server_failure_probability
)

r_task = calculate_task_reliability(
    r_trans, r_exec, r_server
)

print("\nTransmission Reliability:", r_trans)
print("Execution Reliability:", r_exec)
print("Server Reliability:", r_server)
print("Combined Task Reliability:", r_task)


from environment.mathematical_model import calculate_system_reliability

task_reliabilities = [0.95, 0.90, 0.98]

system_reliability = calculate_system_reliability(
    task_reliabilities
)

print("System Reliability:", system_reliability)

from environment.mathematical_model import calculate_objective

objective = calculate_objective(
    system_reliability=0.8379,
    total_delay=1.5,
    total_energy=0.5,
    w_r=0.5,
    w_t=0.3,
    w_e=0.2
)

print("Final Objective Value:", objective)