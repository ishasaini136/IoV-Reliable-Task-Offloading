
import torch

from algorithms.a3c import ActorCritic


# Create Global Network
global_model = ActorCritic(
    state_dim=9,
    action_dim=4
)


# Create Local Network
local_model = ActorCritic(
    state_dim=9,
    action_dim=4
)


# Copy Global Network Parameters to Local Network
local_model.load_state_dict(global_model.state_dict())


# Check whether parameters are equal
same = True

for global_param, local_param in zip(
    global_model.parameters(),
    local_model.parameters()
):

    if not torch.equal(global_param, local_param):
        same = False
        break


print("Global and Local Networks Synchronized:", same)
