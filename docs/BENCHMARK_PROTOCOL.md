# Benchmark protocol

## Variables

- Particle counts: 1,024; 2,048; 4,096; 8,192; 16,384; 32,768; 65,536.
- CUDA block sizes: 128, 256, 512 threads per block.
- Implementations: CPU reference, naive CUDA, tiled CUDA.
- Keep initial particle data, time step, number of steps, and compiler/build configuration fixed within each comparison.

## Measurements

Record CPU runtime, GPU kernel runtime, speed-up (`CPU runtime / GPU kernel runtime`), estimated GFLOP/s, maximum absolute error, maximum component-wise relative error, and verification status. The code estimates 20 floating-point operations per particle pair; this is a convention for an approximate throughput metric, not an instruction-level count.

The current CUDA event measurement excludes memory allocation and host-device copies. Do not compare it directly with an end-to-end CPU application time without explaining this difference. When useful, add a separate end-to-end measurement that includes allocation and transfers.

## Profiling

Use NVTX ranges and Nsight Systems to inspect kernel execution, launch overhead, synchronization, and data transfers. Capture the naive and tiled kernels under the same conditions. Save the `.nsys-rep` output and representative screenshots in `results/` or an external course submission folder, subject to repository size limits.

## Reporting

- Run at least three repetitions for each configuration and report the median or mean consistently.
- State the GPU model, driver, CUDA Toolkit version, CPU model, compiler flags, and operating system.
- Explain whether each timing is kernel-only or end-to-end.
- Do not extrapolate speed-up from one particle count to another.
- If the CPU run at the largest `N` is impractical, state the cutoff and show which comparisons are available.
