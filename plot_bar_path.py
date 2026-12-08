
import argparse
import csv
from pathlib import Path
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_file", help="Path to the tracking CSV")
    args = parser.parse_args()

    x_positions = []
    y_positions = []

    # Read the recorded coordinates
    with open(args.csv_file, newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            x_positions.append(int(row["x_pixels"]))
            y_positions.append(int(row["y_pixels"]))

    if not x_positions:
        print("No coordinates found")
        return

    # Create the bar path graph
    fig, ax = plt.subplots(figsize=(7, 9))

    ax.plot(
        x_positions,
        y_positions,
        color="red",
        linewidth=1.5,
        label="Bar path"
    )

    # Display the start and end positions
    ax.scatter(
        x_positions[0],
        y_positions[0],
        color="green",
        label="Start",
        zorder=3
    )

    ax.scatter(
        x_positions[-1],
        y_positions[-1],
        color="blue",
        label="End",
        zorder=3
    )

    ax.set_title("PowerTrack - Bar Path")
    ax.set_xlabel("X position (pixels)")
    ax.set_ylabel("Y position (pixels)")

    # Match the video coordinate system
    ax.invert_yaxis()
    ax.set_aspect("equal")

    ax.grid(True, alpha=0.3)
    ax.legend()

    # Save the graph
    output_file = Path(args.csv_file).with_suffix(".png")

    fig.tight_layout()
    fig.savefig(output_file, dpi=300)

    print(f"Coordinates plotted: {len(x_positions)}")
    print(f"Graph saved to: {output_file}")

    plt.show()


if __name__ == "__main__":
    main()
