import sumolib
import os

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

NET_FILE = os.path.join(
    PROJECT_DIR, "simulation", "sumo_config",
    "dhanbad_center.net.xml"
)

net = sumolib.net.readNet(NET_FILE)

junctions = []

for node in net.getNodes():
    degree = len(node.getIncoming()) + len(node.getOutgoing())

    if degree >= 3:
        x, y = node.getCoord()
        junctions.append((x, y, node.getID()))

min_x = min(j[0] for j in junctions)
max_x = max(j[0] for j in junctions)

width = (max_x - min_x) / 3

regions = {
    "Western": [],
    "Central": [],
    "Eastern": []
}

for j in junctions:
    x = j[0]

    if x < min_x + width:
        regions["Western"].append(j)
    elif x < min_x + 2 * width:
        regions["Central"].append(j)
    else:
        regions["Eastern"].append(j)

for name, nodes in regions.items():
    print("\n", name, "Region:")
    for node in sorted(nodes):
        print(node)