import random
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from src.env import ParkingEnv
from src.agent import QAgent

# Simple training loop 
def train_agent(episodes=500):
    env = ParkingEnv()
    agent = QAgent(actions=["UP", "DOWN", "LEFT", "RIGHT", "PARK"])
    episode_rewards = []
    for ep in range(episodes):
        state = env.reset()
        done = False
        total = 0
        while not done:
            action = agent.choose_action(state)
            next_state, reward, done = env.step(action)
            agent.learn(state, action, reward, next_state)
            state = next_state
            total += reward
        agent.decay_epsilon()
        episode_rewards.append(total)
    return agent, episode_rewards

# Baselines + evaluation
ACTIONS = ["UP", "DOWN", "LEFT", "RIGHT", "PARK"]

def random_policy(state, env):
    return random.choice(ACTIONS)

def greedy_policy(state, env):
    x, y = state
    tx, ty = env.destination
    dx, dy = tx - x, ty - y
    if state in env.available_spots:
        return "PARK"
    if abs(dx) >= abs(dy):
        return "RIGHT" if dx > 0 else "LEFT"
    else:
        return "DOWN" if dy > 0 else "UP"

def rl_greedy_policy(agent):
    def _policy(state, env):
        old = getattr(agent, "epsilon", 0.0)
        agent.epsilon = 0.0
        action = agent.choose_action(state)
        agent.epsilon = old
        return action
    return _policy

def manhattan(a, b):
    return abs(a[0]-b[0]) + abs(a[1]-b[1])

def evaluate(env_factory, policy_fn, n_episodes=100):
    from statistics import mean
    steps_list, dists_list = [], []
    success_le_15 = 0
    invalid_attempts, total_park_actions = 0, 0
    for _ in range(n_episodes):
        env = env_factory()
        state = env.reset()
        done = False
        steps = 0
        parked = False
        final_pos = None
        while not done:
            action = policy_fn(state, env)
            next_state, reward, done = env.step(action)
            steps += 1
            if action == "PARK":
                total_park_actions += 1
                if (reward == -10) and (done is False):
                    invalid_attempts += 1
            if done and action == "PARK":
                parked = True
                final_pos = next_state
            state = next_state
        if parked and final_pos is not None:
            dists_list.append(manhattan(final_pos, env.destination))
            steps_list.append(steps)
            if steps <= 15:
                success_le_15 += 1
    return {
        "avg_steps": mean(steps_list) if steps_list else None,
        "avg_distance": mean(dists_list) if dists_list else None,
        "success_rate_le_15": success_le_15 / n_episodes,
        "invalid_rate": (invalid_attempts / total_park_actions) if total_park_actions else 0.0,
    }

def plot_learning_curve(rewards):
    fig = plt.figure(figsize=(8,3))
    plt.plot(rewards, label="Reward per episode")
    plt.xlabel("Episode"); plt.ylabel("Reward")
    plt.title("Learning curve"); plt.grid(True); plt.legend()
    return fig

def plot_episode_path(path, destination):
    xs = [p[0] for p in path]; ys = [p[1] for p in path]
    grid = 10
    fig = plt.figure(figsize=(4,4))
    plt.plot(xs, ys, marker='o', linestyle='-', label="Path")
    plt.scatter(path[0][0], path[0][1], c='green', s=100, label="Start")
    plt.scatter(destination[0], destination[1], c='red', s=100, label="Destination")
    plt.scatter(path[-1][0], path[-1][1], c='orange', s=100, label="Final Parking")
    plt.xlim(-0.5, grid-0.5); plt.ylim(-0.5, grid-0.5)
    plt.gca().invert_yaxis(); plt.grid(True)
    plt.xticks(range(grid)); plt.yticks(range(grid))
    plt.legend(); plt.tight_layout()
    return fig

def simulate_episode(agent):
    env = ParkingEnv()
    state = env.reset()
    done = False
    path = [state]; rewards = []
    
    old = getattr(agent, "epsilon", 0.0); agent.epsilon = 0.0
    while not done:
        action = agent.choose_action(state)
        next_state, reward, done = env.step(action)
        path.append(next_state); rewards.append(reward)
        state = next_state
    agent.epsilon = old
    return path, env.destination, rewards

# Streamlit UI 
st.set_page_config(page_title="SmartParkRL Demo", layout="centered")
st.title("SmartParkRL — Parking RL Demo")

with st.sidebar:
    st.header("Controls")
    episodes = st.slider("Training episodes", 50, 2000, 500, step=50)
    eval_eps = st.slider("Evaluation episodes", 20, 500, 100, step=20)
    run = st.button("Train & Evaluate")

# cache resources to speed re-runs
if "agent" not in st.session_state:
    st.session_state.agent = None
if "rewards" not in st.session_state:
    st.session_state.rewards = None

if run:
    random.seed(42)
    st.info("Training… please wait")
    agent, rewards = train_agent(episodes=episodes)
    st.session_state.agent = agent
    st.session_state.rewards = rewards

    st.subheader("Learning curve")
    st.pyplot(plot_learning_curve(rewards))

    st.subheader("Evaluation")
    env_factory = lambda: ParkingEnv()
    rl_res     = evaluate(env_factory, rl_greedy_policy(agent), n_episodes=eval_eps)
    greedy_res = evaluate(env_factory, greedy_policy,            n_episodes=eval_eps)
    random_res = evaluate(env_factory, random_policy,            n_episodes=eval_eps)

    df = pd.DataFrame({
        "Metric": [
            "Avg. Steps to Park",
            "Avg. Distance to Destination (tiles)",
            "Success Rate (≤15 steps)",
            "Invalid Parking Attempts",
        ],
        "Random Agent": [
            f"{random_res['avg_steps']:.1f}" if random_res['avg_steps'] is not None else "—",
            f"{random_res['avg_distance']:.1f}" if random_res['avg_distance'] is not None else "—",
            f"{random_res['success_rate_le_15']*100:.0f}%",
            f"{random_res['invalid_rate']*100:.0f}%",
        ],
        "Greedy Agent": [
            f"{greedy_res['avg_steps']:.1f}" if greedy_res['avg_steps'] is not None else "—",
            f"{greedy_res['avg_distance']:.1f}" if greedy_res['avg_distance'] is not None else "—",
            f"{greedy_res['success_rate_le_15']*100:.0f}%",
            f"{greedy_res['invalid_rate']*100:.0f}%",
        ],
        "SmartParkRL (Q-learning)": [
            f"{rl_res['avg_steps']:.1f}" if rl_res['avg_steps'] is not None else "—",
            f"{rl_res['avg_distance']:.1f}" if rl_res['avg_distance'] is not None else "—",
            f"{rl_res['success_rate_le_15']*100:.0f}%",
            f"{rl_res['invalid_rate']*100:.0f}%",
        ],
    })
    st.dataframe(df, use_container_width=True)

    st.subheader("One-episode demo")
    path, dest, _ = simulate_episode(agent)
    st.pyplot(plot_episode_path(path, dest))

else:
    st.caption("Set episodes and click **Train & Evaluate** to run a live demo.")
