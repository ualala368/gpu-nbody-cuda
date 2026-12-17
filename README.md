# GPU-Accelerated 2D N-Body Gravitational Simulation

A CUDA course project that simulates the gravitational interaction of two particle clusters in 2D. The repository is organized to compare a single-threaded C++ reference, a naive CUDA kernel, and an optimized CUDA kernel using shared-memory tiling and a Structure of Arrays (SoA) layout.

> **Project status:** starter implementation / proposal scaffold. Benchmark numbers, profiler screenshots, and final conclusions must be generated on the team’s actual CUDA hardware. No speed-up or GFLOP/s result is assumed here.

## Project goals

- Implement a deterministic 2D particle generator for two interacting clusters.
- Build a single-threaded CPU reference implementation.
- Implement a naive CUDA kernel with one thread per target particle.
- Implement shared-memory tiling with `__syncthreads()` and SoA memory storage.
- Keep particle state resident on the GPU across time steps using ping-pong buffers.
- Verify GPU output against the CPU reference.
- Benchmark particle counts from **1,024 to 65,536**, multiple block sizes, speed-up, and estimated GFLOP/s.
- Add NVTX ranges for Nsight Systems and export a 2D animation with Python.

## Repository layout

```text
gpu-nbody-cuda/
├── CMakeLists.txt
├── README.md
├── include/
│   └── nbody.hpp
├── src/
│   └── main.cu
├── scripts/
│   ├── plot_benchmarks.py
│   └── animate_particles.py
├── docs/
│   ├── BENCHMARK_PROTOCOL.md
│   └── TEAM_WORKFLOW.md
└── results/
    └── .gitkeep
```

## Requirements

- NVIDIA GPU with a CUDA-capable driver.
- CUDA Toolkit with `nvcc` and CMake (3.24+).
- C++17 compiler.
- Python 3.9+ with `pandas` and `matplotlib` for plots and animation.
- Optional: Nsight Systems (`nsys`) and NVTX support.

## Build

From the repository root:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

To compile with NVTX instrumentation (when the NVTX library is available in your CUDA Toolkit installation):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DNBODY_ENABLE_NVTX=ON
cmake --build build -j
```

## Run a correctness test

Run a small case first:

```bash
./build/nbody --n 1024 --steps 10 --mode all --block 256
```

The executable prints CPU runtime, GPU kernel runtime, speed-up, estimated GFLOP/s, and numerical error. `PASS` means the maximum absolute difference is within the combined tolerance used by the checker. The checker also reports the maximum component-wise relative error, which can be sensitive for values close to zero.

Available modes:

```bash
./build/nbody --mode cpu --n 1024 --steps 10
./build/nbody --mode naive --n 1024 --steps 10 --block 256
./build/nbody --mode optimized --n 1024 --steps 10 --block 256
./build/nbody --mode all --n 1024 --steps 10 --block 256
```

## Benchmark sweep

The full sweep covers `N = 1,024, 2,048, 4,096, 8,192, 16,384, 32,768, 65,536` and CUDA block sizes 128, 256, and 512:

```bash
mkdir -p results
./build/nbody --sweep --steps 1 --mode all --csv results/benchmark.csv
python scripts/plot_benchmarks.py results/benchmark.csv --out-dir results
```

**Important:** pairwise work grows quadratically. The CPU reference at `N=65,536` can take a long time. Start with small values and increase gradually; record any maximum size that is impractical on the available CPU/GPU. Run repeated trials and report the measurement method in the final report. The reported GFLOP/s is an estimate based on approximately 20 floating-point operations per evaluated particle pair; document this assumption when presenting results.

The CUDA event timing covers the repeated GPU kernel launches and execution, but excludes initial allocation and host-to-device / device-to-host copies. This is useful for kernel-focused comparison, but it is not an end-to-end application latency measurement.

## Generate a 2D animation

For a small demonstration case, export frames from the CPU reference:

```bash
./build/nbody --mode cpu --n 500 --steps 100 --write-frames results/frames.csv
python scripts/animate_particles.py results/frames.csv --out results/nbody_animation.gif
```

Keep the frame count and particle count modest because the CSV stores every particle at every saved step. The CPU-generated animation is a visualization of the same model; the GPU correctness comparison remains a separate check.

## Nsight Systems profiling

When built with `-DNBODY_ENABLE_NVTX=ON`:

```bash
nsys profile --trace=cuda,nvtx,osrt -o results/nbody_profile \
  ./build/nbody --n 8192 --steps 10 --mode optimized --block 256
```

Open the resulting report in Nsight Systems and inspect kernel durations, launch gaps, synchronization, and host-device transfers. Compare naive and optimized runs using identical input, step count, block size, and timing methodology.

## Numerical model

For target particle \(i\), the acceleration is computed as

\[
\mathbf{a}_i = G \sum_{j\ne i} m_j
\frac{\mathbf{r}_j-\mathbf{r}_i}
{\left(\lVert\mathbf{r}_j-\mathbf{r}_i\rVert^2+\varepsilon^2\right)^{3/2}}.
\]

The softening term \(\varepsilon\) avoids a singularity when particles get extremely close. The implementation uses semi-implicit Euler integration: update velocity, then update position. CPU and GPU use the same normalized initial conditions and integration rule.

## Implementation notes

- **Naive kernel:** one CUDA thread owns one target particle and reads the source arrays directly from global memory.
- **Tiled kernel:** each block cooperatively loads a tile of `x`, `y`, and `mass` into shared memory. The first `__syncthreads()` ensures the tile is ready; the second prevents overwriting it before all active threads finish using it. Out-of-range threads in the final block still participate in both barriers.
- **SoA:** `x[]`, `y[]`, `vx[]`, `vy[]`, and `mass[]` are stored as separate arrays. Consecutive lanes access consecutive elements for each property.
- **Device-resident loop:** initial data is copied to the GPU once; two state buffers are alternated between steps; only the final state is copied back for verification.
- **Block tuning:** benchmark multiple block sizes rather than assuming one configuration is best on every GPU.

## Team

Replace the placeholders with the actual team members in the README and presentation:

| Member | Implementation responsibility | Presentation section |
|---|---|---|
| Member 1 | Particle generator, CPU reference, numerical checker, naive GPU kernel | N-Body problem, CPU baseline, naive GPU baseline |
| Member 2 | SoA layout, shared-memory tiling, synchronization, bounds handling, block/tile tuning | Global-memory bottleneck and CUDA optimizations |
| Member 3 | NVTX, Nsight Systems, benchmark sweeps, plots, Python animation, slide integration | Profiling, scaling results, visualization, conclusions |

## License

Add the license required by your course or team before publishing the repository.
