# Suggested GitHub workflow

## Initial setup

1. Create a public or private repository named `gpu-nbody-cuda` (follow the course rules).
2. Add the three team members as collaborators.
3. Push this starter project to the `main` branch.
4. Create a `dev` integration branch.

## Suggested branches

- `feature/cpu-reference`
- `feature/naive-kernel`
- `feature/shared-memory-tiling`
- `feature/benchmark-profiling`
- `feature/python-visualization`

## Collaboration rules

- Each member works on a separate feature branch.
- Open pull requests into `dev`; review and test before merging.
- Merge `dev` into `main` only when the code builds and the README commands work.
- Commit source code, scripts, documentation, and small plots/CSVs only. Avoid committing build folders, large profiler traces, or generated frame dumps unless required by the instructor.
- Use GitHub Issues for tasks and bugs; assign each issue to one owner.

## First commits

1. `chore: add CUDA project scaffold and build instructions`
2. `feat: add CPU reference and particle initialization`
3. `feat: add naive CUDA N-body kernel`
4. `perf: add shared-memory tiled CUDA kernel`
5. `test: add CPU-GPU numerical verification`
6. `perf: add benchmark sweep and NVTX profiling`
7. `feat: add Python plots and 2D animation`
