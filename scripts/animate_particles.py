#!/usr/bin/env python3
"""Render a 2D animation from --write-frames CSV output."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", nargs="?", default="results/frames.csv")
    parser.add_argument("--out", default="results/nbody_animation.gif")
    parser.add_argument("--fps", type=int, default=20)
    args = parser.parse_args()

    frame_path = Path(args.csv)
    if not frame_path.exists():
        raise SystemExit(f"Frame CSV not found: {frame_path}")

    data = pd.read_csv(frame_path)
    required = {"step", "id", "x", "y", "mass"}
    if not required.issubset(data.columns):
        raise SystemExit(f"CSV must contain columns: {', '.join(sorted(required))}")

    steps = sorted(data["step"].unique())
    if not steps:
        raise SystemExit("No frames found in CSV.")

    fig, ax = plt.subplots(figsize=(7, 7))
    first = data[data["step"] == steps[0]]
    scatter = ax.scatter(first["x"], first["y"], s=10)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    title = ax.set_title(f"2D N-Body simulation · step {steps[0]}")
    ax.grid(True, alpha=0.2)

    all_x = data["x"]
    all_y = data["y"]
    padding = 0.08
    dx = max(float(all_x.max() - all_x.min()), 1e-3)
    dy = max(float(all_y.max() - all_y.min()), 1e-3)
    ax.set_xlim(float(all_x.min()) - padding * dx, float(all_x.max()) + padding * dx)
    ax.set_ylim(float(all_y.min()) - padding * dy, float(all_y.max()) + padding * dy)

    def update(step: int):
        current = data[data["step"] == step]
        scatter.set_offsets(current[["x", "y"]].to_numpy())
        title.set_text(f"2D N-Body simulation · step {step}")
        return scatter, title

    animation = FuncAnimation(fig, update, frames=steps, interval=1000 / args.fps, blit=False)
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    animation.save(output, writer=PillowWriter(fps=args.fps))
    plt.close(fig)
    print(f"Animation saved to: {output.resolve()}")


if __name__ == "__main__":
    main()
