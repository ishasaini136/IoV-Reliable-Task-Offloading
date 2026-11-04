
from stable_baselines3 import DQN
from environment.offloading_env import IoVOffloadingEnv


def test_dqn():

    env = IoVOffloadingEnv()

    try:
        # Load trained model
        model = DQN.load("models/dqn_iov", env=env)

        obs, info = env.reset()

        total_reward = 0.0
        step = 0
        done = False

        # Initialize counters BEFORE the loop
        action_counts = {
            0: 0,
            1: 0,
            2: 0,
            3: 0
        }

        success_count = 0
        failure_count = 0

        print("\n===== DQN TASK OFFLOADING DEMO =====")

        while not done:

            action, _states = model.predict(
                obs, deterministic=True
            )

            action = int(action)

            obs, reward, terminated, truncated, info = env.step(action)

            # Update total reward and steps
            total_reward += float(reward)
            step += 1

            # IMPORTANT: These updates must be INSIDE the loop
            action_counts[action] += 1

            if info.get("success", False):
                success_count += 1
            else:
                failure_count += 1

            done = terminated or truncated

            action_name = (
                "Local Execution" if action == 0
                else f"MEC Server {action}"
            )

            print(f"\nTask Step: {step}")
            print(f"Selected Action: {action_name}")
            print(f"Delay: {info.get('delay', 'N/A')}")
            print(f"Energy: {info.get('energy', 'N/A')}")
            print(f"Reliability: {info.get('reliability', 'N/A')}")
            print(f"Success: {info.get('success', 'N/A')}")

        # Final results
        print("\n===== FINAL RESULTS =====")
        print("Total Steps:", step)
        print("Total Reward:", total_reward)

        print("\n===== ACTION DISTRIBUTION =====")
        print("Local Execution:", action_counts[0])
        print("MEC Server 1:", action_counts[1])
        print("MEC Server 2:", action_counts[2])
        print("MEC Server 3:", action_counts[3])

        print("\n===== SUCCESS RATE =====")
        print("Successful Tasks:", success_count)
        print("Failed Tasks:", failure_count)

        if step > 0:
            success_rate = (success_count / step) * 100
            print(f"Success Rate: {success_rate:.2f}%")

    finally:
        env.close()


if __name__ == "__main__":
    test_dqn()
