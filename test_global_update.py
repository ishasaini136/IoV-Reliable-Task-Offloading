
import torch
import torch.optim as optim

from algorithms.a3c import ActorCritic


def main():

    print("Program started")

    # STEP 1: Create Global Network
    global_model = ActorCritic(state_dim=9, action_dim=4)

    # STEP 2: Create Local Network
    local_model = ActorCritic(state_dim=9, action_dim=4)

    # STEP 3: Synchronize Local Network with Global Network
    local_model.load_state_dict(global_model.state_dict())

    # STEP 4: Create Optimizer for Global Network
    optimizer = optim.Adam(global_model.parameters(), lr=0.001)

    # STEP 5: Create a sample state
    state = torch.rand(9, dtype=torch.float32)

    # STEP 6: Forward pass through Local Network
    action_logits, state_value = local_model(state)

    # STEP 7: Create action distribution
    distribution = torch.distributions.Categorical(logits=action_logits)

    # STEP 8: Select an action
    action = distribution.sample()

    # STEP 9: Calculate log probability
    log_prob = distribution.log_prob(action)

    # STEP 10: Define sample target return
    target_return = torch.tensor(1.0, dtype=torch.float32)

    # STEP 11: Calculate advantage
    advantage = target_return - state_value.squeeze()

    # STEP 12: Calculate losses
    actor_loss = -log_prob * advantage.detach()

    critic_loss = 0.5 * advantage.pow(2)

    entropy = distribution.entropy()

    total_loss = actor_loss + 0.5 * critic_loss - 0.01 * entropy

    # STEP 13: Calculate gradients on Local Network
    local_model.zero_grad()
    total_loss.backward()

    # STEP 14: Transfer gradients to Global Network
    optimizer.zero_grad()

    for global_param, local_param in zip(
        global_model.parameters(),
        local_model.parameters()
    ):
        if local_param.grad is not None:
            global_param.grad = local_param.grad.detach().clone()

    # STEP 15: Update Global Network
    optimizer.step()

    # STEP 16: Synchronize Local Network again
    local_model.load_state_dict(global_model.state_dict())

    # STEP 17: Verify synchronization
    synchronized = all(
        torch.equal(global_param, local_param)
        for global_param, local_param in zip(
            global_model.parameters(),
            local_model.parameters()
        )
    )

    print("Selected Action:", action.item())
    print("Total Loss:", total_loss.item())
    print("Local gradients calculated:", True)
    print("Global network updated:", True)
    print("Local network synchronized:", synchronized)

    print("Program completed")


if __name__ == "__main__":
    main()
