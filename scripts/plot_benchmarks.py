#!/usr/bin/env python3
"""Create benchmark plots from the CSV written by the nbody executable."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", nargs="?", default="results/benchmark.csv")
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not csv_path.exists():
        raise SystemExit(f"Benchmark CSV not found: {csv_path}")

    data = pd.read_csv(csv_path)
    if data.empty:
        raise SystemExit("Benchmark CSV is empty.")

    # Average repeated runs for each N / implementation / block-size tuple.
    gpu = data[data["implementation"].isin(["naive_gpu", "optimized_gpu"])].copy()
    if not gpu.empty:
        grouped = (gpu.groupby(["N", "implementation", "block_size"], as_index=False)
                   [["runtime_ms", "speedup", "gflops"]].mean())

        fig, ax = plt.subplots(figsize=(8, 5))
        for (implementation, block_size), part in grouped.groupby(["implementation", "block_size"]):
            part = part.sort_values("N")
            ax.plot(part["N"], part["runtime_ms"], marker="o",
                    label=f"{implementation}, block={block_size}")
        cpu = data[data["implementation"] == "cpu"].groupby("N", as_index=False)["runtime_ms"].mean()
        if not cpu.empty:
            ax.plot(cpu["N"], cpu["runtime_ms"], marker="s", linestyle="--", label="CPU reference")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("Number of particles (N)")
        ax.set_ylabel("Runtime (ms)")
        ax.set_title("N-Body runtime by implementation")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / "runtime_comparison.png", dpi=180)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 5))
        for (implementation, block_size), part in grouped.groupby(["implementation", "block_size"]):
            part = part.sort_values("N")
            ax.plot(part["N"], part["speedup"], marker="o",
                    label=f"{implementation}, block={block_size}")
        ax.axhline(1.0, linestyle="--", linewidth=1)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Number of particles (N)")
        ax.set_ylabel("Speed-up vs CPU (x)")
        ax.set_title("CUDA speed-up by particle count")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / "speedup.png", dpi=180)
        plt.close(fig)

    print(f"Plots saved in: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
