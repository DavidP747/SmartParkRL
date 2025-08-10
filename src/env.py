import numpy as np
import random

class ParkingEnv:
    def __init__(self, grid_size=10, parking_spots=None, destination=(5, 5)):
        self.grid_size = grid_size
        self.agent_pos = (0, 0)
        self.destination = destination
        self.steps = 0
        self.max_steps = 30

        self.parking_spots = parking_spots if parking_spots else [(3,3), (6,4), (7,7)]
        self.available_spots = set(random.sample(self.parking_spots, k=len(self.parking_spots)-1))

    def reset(self):
        self.agent_pos = (0, 0)
        self.steps = 0
        return self.agent_pos

    def step(self, action):
        x, y = self.agent_pos
        self.steps += 1

        if action == "UP": y = max(0, y - 1)
        elif action == "DOWN": y = min(self.grid_size - 1, y + 1)
        elif action == "LEFT": x = max(0, x - 1)
        elif action == "RIGHT": x = min(self.grid_size - 1, x + 1)
        elif action == "PARK":
            if self.agent_pos in self.available_spots:
                dist = abs(x - self.destination[0]) + abs(y - self.destination[1])
                reward = 10 if dist <= 2 else 5 if dist <= 5 else -5
                return self.agent_pos, reward, True
            else:
                return self.agent_pos, -10, False

        self.agent_pos = (x, y)
        if self.steps >= self.max_steps:
            return self.agent_pos, -10, True

        return self.agent_pos, -1, False
