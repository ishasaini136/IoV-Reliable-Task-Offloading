import traci
import sumolib
import os

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

CONFIG_DIR = os.path.join(PROJECT_DIR, "simulation", "sumo_config")

NET_FILE = os.path.join(CONFIG_DIR, "dhanbad_center.net.xml")
CONFIG_FILE = os.path.join(CONFIG_DIR, "dhanbad.sumocfg")

# Create results folder
RESULT_DIR = os.path.join(PROJECT_DIR, "simulation", "results")
os.makedirs(RESULT_DIR, exist_ok=True)

# Read network
net = sumolib.net.readNet(NET_FILE)

# Start SUMO
sumo_binary = sumolib.checkBinary("sumo-gui")

sumo_cmd = [
    sumo_binary,
    "-c", CONFIG_FILE
]

traci.start(sumo_cmd)

# Save network boundary and vehicle data
output_file = os.path.join(RESULT_DIR, "sumo_output.txt")

with open(output_file, "w") as file:

    boundary = net.getBoundary()

    file.write("Network Boundary: " + str(boundary) + "\n\n")

    for step in range(600):

        traci.simulationStep()

        vehicles = traci.vehicle.getIDList()

        file.write("Simulation Step: " + str(step) + "\n")

        for vehicle in vehicles:

            position = traci.vehicle.getPosition(vehicle)
            speed = traci.vehicle.getSpeed(vehicle)
            road = traci.vehicle.getRoadID(vehicle)

            file.write(
                f"{vehicle} {position} {speed} {road}\n"
            )

        file.write("\n")

traci.close()

print("Data saved successfully!")
print("File location:", output_file)
print("Network Boundary:", boundary)