import matplotlib.pyplot as plt
from src.env import ParkingEnv

def simulate_episode(agent):
    env = ParkingEnv()
    state = env.reset()
    done = False

    path = [state]
    rewards = []

    while not done:
        action = agent.choose_action(state)
        next_state, reward, done = env.step(action)
        path.append(next_state)
        rewards.append(reward)
        state = next_state

    return path, env.destination, rewards
