import numpy as np
import random

class QAgent:
    def __init__(self, actions, alpha=0.1, gamma=0.9, epsilon=1.0, epsilon_decay=0.995):
        self.q_table = {}
        self.actions = actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay

    def get_q(self, state, action):
        return self.q_table.get((state, action), 0.0)

    def choose_action(self, state):
        if random.random() < self.epsilon:
            return random.choice(self.actions)
        else:
            q_vals = [self.get_q(state, a) for a in self.actions]
            max_q = max(q_vals)
            return self.actions[q_vals.index(max_q)]

    def learn(self, state, action, reward, next_state):
        q_predict = self.get_q(state, action)
        max_q_next = max([self.get_q(next_state, a) for a in self.actions])
        q_target = reward + self.gamma * max_q_next
        self.q_table[(state, action)] = q_predict + self.alpha * (q_target - q_predict)

    def decay_epsilon(self):
        self.epsilon *= self.epsilon_decay
