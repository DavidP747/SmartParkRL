from src.train import train_agent, plot_rewards
from src.visuals import plot_episode_path
from src.simulate import simulate_episode

if __name__ == "__main__":
    agent, rewards = train_agent(episodes=1000)
    plot_rewards(rewards)

path, destination, ep_rewards = simulate_episode(agent)
plot_episode_path(path, destination)