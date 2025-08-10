import matplotlib.pyplot as plt

def plot_episode_path(path, destination):
    grid_size = 10
    grid = [[0 for _ in range(grid_size)] for _ in range(grid_size)]

    x_vals = [p[0] for p in path]
    y_vals = [p[1] for p in path]

    plt.figure(figsize=(6, 6))
    plt.plot(x_vals, y_vals, marker='o', linestyle='-', color='blue', label="Agent Path")

    # Start
    plt.scatter(path[0][0], path[0][1], c='green', s=100, label="Start")
    # Destination
    plt.scatter(destination[0], destination[1], c='red', s=100, label="Destination")
    # Final parking spot
    plt.scatter(path[-1][0], path[-1][1], c='orange', s=100, label="Final Parking")

    plt.title("SmartParkRL - Agent Path for One Episode")
    plt.xlim(-0.5, grid_size - 0.5)
    plt.ylim(-0.5, grid_size - 0.5)
    plt.gca().invert_yaxis()
    plt.grid(True)
    plt.xticks(range(grid_size))
    plt.yticks(range(grid_size))
    plt.legend()
    plt.tight_layout()
    plt.show()
