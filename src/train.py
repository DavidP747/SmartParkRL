from src.env import ParkingEnv
from src.agent import QAgent
import matplotlib.pyplot as plt

def train_agent(episodes=1000):
    env = ParkingEnv()
    agent = QAgent(actions=["UP", "DOWN", "LEFT", "RIGHT", "PARK"])

    episode_rewards = []

    for ep in range(episodes):
        state = env.reset()
        done = False
        total_reward = 0

        while not done:
            action = agent.choose_action(state)
            next_state, reward, done = env.step(action)
            agent.learn(state, action, reward, next_state)
            state = next_state
            total_reward += reward

        episode_rewards.append(total_reward)
        agent.decay_epsilon()

        if ep % 100 == 0:
            print(f"Episode {ep:4d} | Total Reward: {total_reward:5.2f} | Epsilon: {agent.epsilon:.3f}")

    return agent, episode_rewards


def plot_rewards(episode_rewards):
    plt.figure(figsize=(10, 5))
    plt.plot(episode_rewards, label="Total Reward per Episode")
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.title("SmartParkRL Learning Curve")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

