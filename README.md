# IoV-Reliable-Task-# Reliable Task Offloading in Internet of Vehicles (IoV) Using Reinforcement Learning

## 1. Project Overview

This project focuses on reliable task offloading in an Internet of Vehicles (IoV) environment using Reinforcement Learning (RL).

The objective is to select an appropriate execution location for computational tasks while considering service reliability, task completion delay, and energy consumption.

The project implements three Reinforcement Learning algorithms:
- Deep Q-Network (DQN)
- Asynchronous Advantage Actor-Critic (A3C)
- Proximal Policy Optimization (PPO)

Their performance is compared with traditional task scheduling and offloading approaches, including HEFT, FFY, and Reliable Offloading, along with a Hybrid Greedy policy.

## 2. Project Structure

```text
IoV-Reliable-Task-Offloading/
│
├── algorithms/          # DQN, A3C, PPO and baseline algorithms
├── environment/         # Offloading environment and mathematical model
├── data/                # Task dataset
├── models/              # Trained model checkpoints
├── results/             # Evaluation results and comparison graphs
├── simulation/
│   ├── sumo_config/     # SUMO network, route and configuration files
│   └── results/         # Mobility simulation outputs and graphs
│
├── train_ppo.py         # PPO training
├── train_a3c.py         # A3C training
├── evaluate_baselines.py
├── find_mec_candidates.py
├── generate_summary.py
├── README.md
└── requirements.txt
```

## 3. Technologies Used

- Python
- SUMO (Simulation of Urban Mobility)
- TraCI
- NumPy
- Pandas
- Matplotlib
- PyTorch
- Stable-Baselines3 (if required by the DQN implementation)

## 4. Simulation Environment

The vehicular mobility simulation uses the Dhanbad road network in SUMO.

Key configuration details:
- Road network: Dhanbad
- Number of junctions: 64
- Number of MEC servers: 3
- Task dataset: 1000 tasks
- Task execution options: Local execution or offloading to one of three MEC servers.

SUMO and TraCI are used to simulate vehicle movement and extract mobility information.

## 5. Performance Metrics

The algorithms are evaluated using the following metrics:

- **Service Reliability:** Measures the reliability of task execution.
- **Task Completion Delay:** Measures the time required to complete a task.
- **Energy Consumption:** Measures the energy used during task execution and transmission.
- **Task Success Rate:** Measures the proportion of successfully completed tasks.
- **Reward:** Represents the objective-based feedback received by the RL agent.

## 6. Installation

Install the required Python libraries:

```bash
pip install -r requirements.txt
```

SUMO must be installed separately and configured so that its executable tools and TraCI libraries are accessible.

## 7. Running the Project

Run commands from the project root directory.

### Train A3C

```bash
python train_a3c.py
```

### Train PPO

```bash
python train_ppo.py
```

### Evaluate Baselines

```bash
python evaluate_baselines.py
```

### Generate Result Summary

```bash
python generate_summary.py
```

The DQN implementation, evaluation scripts, and other experimental scripts are available in the project files.

## 8. Results

The `results/` directory contains training and evaluation CSV files, algorithm comparison results, and generated performance graphs.

The `simulation/results/` directory contains vehicular mobility data and SUMO-related graphs.