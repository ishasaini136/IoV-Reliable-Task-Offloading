class RolloutBuffer:

    def __init__(self):
        self.states = []
        self.actions = []
        self.rewards = []
        self.next_states = []
        self.log_probs = []
        self.values = []
        self.terminateds = []
        self.truncateds = []

    def add(self, state, action, reward, next_state,
            log_prob, value, terminated, truncated):

        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.next_states.append(next_state)
        self.log_probs.append(log_prob)
        self.values.append(value)
        self.terminateds.append(terminated)
        self.truncateds.append(truncated)

    def clear(self):
        self.states.clear()
        self.actions.clear()
        self.rewards.clear()
        self.next_states.clear()
        self.log_probs.clear()
        self.values.clear()
        self.terminateds.clear()
        self.truncateds.clear()