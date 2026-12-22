# GPU-Accelerated 2D N-Body Simulation

CUDA project simulating gravitational interactions between particles in 2D. It compares a CPU reference, a naive GPU kernel and an optimized GPU kernel.

## Features

- CPU reference and numerical validation.
- Naive CUDA implementation.
- Optimized CUDA with SoA layout, shared-memory tiling and `__syncthreads()`.
- GPU-resident simulation steps.
- Benchmarks, Nsight Systems profiling and 2D animation.

## Requirements

- NVIDIA GPU and CUDA Toolkit (`nvcc`).
- CMake 3.24+ and a C++17 compiler.
- Python 3.9+ with `pandas` and `matplotlib` (plots and animation).

## Build and run

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/nbody --n 1024 --steps 10 --mode all --block 256
```

Available modes: `cpu`, `naive`, `optimized`, `all`.

## Benchmarks and profiling

```bash
./build/nbody --sweep --steps 1 --mode all --csv results/benchmark.csv
python scripts/plot_benchmarks.py results/benchmark.csv --out-dir results
nsys profile --trace=cuda,nvtx,osrt -o results/nbody_profile ./build/nbody --n 8192 --steps 10 --mode optimized --block 256
```

Benchmark sizes: `N = 1,024–65,536`. Results must be measured on the team's GPU; no performance results are included yet.

## Repository

```text
include/   headers
src/       CUDA and CPU implementation
scripts/   benchmark plots and particle animation
docs/      project notes
results/   benchmark outputs and visualizations
```

## Team

- **Antonio López:** particle generator, CPU reference, validation and naive CUDA.
- **Sergio Montañés:** optimized CUDA, SoA and shared-memory tiling.
- **Jorge Guerrero:** profiling, benchmarks, plots and animation.
