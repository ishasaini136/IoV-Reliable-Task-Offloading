import sumolib
import os

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

NET_FILE = os.path.join(
    PROJECT_DIR,
    "simulation",
    "sumo_config",
    "dhanbad_center.net.xml"
)

RESULT_DIR = os.path.join(
    PROJECT_DIR,
    "simulation",
    "results"
)

os.makedirs(RESULT_DIR, exist_ok=True)

net = sumolib.net.readNet(NET_FILE)

# Three approximate regions of the network
targets = {
    "Western": (2285, 4105),
    "Central": (6854, 4105),
    "Eastern": (11423, 4105)
}

output_file = os.path.join(RESULT_DIR, "mec_candidates.txt")

with open(output_file, "w") as file:

    for region, target in targets.items():

        candidates = []

        for node in net.getNodes():

            incoming = len(node.getIncoming())
            outgoing = len(node.getOutgoing())

            if incoming + outgoing >= 3:

                x, y = node.getCoord()

                distance = (
                    (x - target[0]) ** 2 +
                    (y - target[1]) ** 2
                ) ** 0.5

                candidates.append(
                    (distance, node.getID(), x, y)
                )

        candidates.sort()

        file.write(f"\n{region} Region:\n")

        for candidate in candidates[:5]:
            file.write(str(candidate) + "\n")

print("MEC candidate coordinates saved!")
print(output_file)