#include "nbody.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(NBODY_USE_NVTX)
#include <nvtx3/nvToolsExt.h>
#define NBODY_NVTX_PUSH(name) nvtxRangePushA(name)
#define NBODY_NVTX_POP() nvtxRangePop()
#else
#define NBODY_NVTX_PUSH(name) ((void)0)
#define NBODY_NVTX_POP() ((void)0)
#endif

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        const cudaError_t error__ = (call);                                     \
        if (error__ != cudaSuccess) {                                           \
            throw std::runtime_error(std::string("CUDA error at ") + __FILE__ + \
                                     ":" + std::to_string(__LINE__) + ": " +   \
                                     cudaGetErrorString(error__));              \
        }                                                                       \
    } while (0)

namespace {
constexpr float kEstimatedFlopsPerPair = 20.0f; // Approximate; see README.
constexpr float kAbsoluteTolerance = 1.0e-4f;
constexpr float kRelativeTolerance = 5.0e-3f;

struct Options {
    int n = 1024;
    int steps = 10;
    int block_size = 256;
    std::string mode = "all";
    std::string csv_path;
    std::string frames_path;
    bool sweep = false;
    float dt = 1.0e-3f;
};

struct TimedParticles {
    Particles particles;
    float kernel_ms = 0.0f;
};

struct ErrorMetrics {
    float max_absolute = 0.0f;
    float max_component_relative = 0.0f;
    float max_reference_magnitude = 0.0f;
    bool passed = false;
};

void print_usage(const char* executable) {
    std::cout
        << "Usage: " << executable << " [options]\n\n"
        << "Options:\n"
        << "  --n N                 Number of particles (default: 1024)\n"
        << "  --steps S             Simulation time steps (default: 10)\n"
        << "  --block B             CUDA threads per block (default: 256)\n"
        << "  --mode MODE           all | cpu | naive | optimized (default: all)\n"
        << "  --sweep               Run N = 1024 ... 65536 and blocks 128/256/512\n"
        << "  --csv PATH            Append benchmark results to a CSV file\n"
        << "  --write-frames PATH   Export CPU reference frames for the Python animation\n"
        << "  --dt VALUE            Time step (default: 0.001)\n"
        << "  --help                Show this help\n";
}

Options parse_options(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next_value = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error(std::string("Missing value after ") + flag);
            }
            return argv[++i];
        };

        if (arg == "--help") {
            print_usage(argv[0]);
            std::exit(0);
        } else if (arg == "--n") {
            options.n = std::stoi(next_value("--n"));
        } else if (arg == "--steps") {
            options.steps = std::stoi(next_value("--steps"));
        } else if (arg == "--block") {
            options.block_size = std::stoi(next_value("--block"));
        } else if (arg == "--mode") {
            options.mode = next_value("--mode");
        } else if (arg == "--csv") {
            options.csv_path = next_value("--csv");
        } else if (arg == "--write-frames") {
            options.frames_path = next_value("--write-frames");
        } else if (arg == "--dt") {
            options.dt = std::stof(next_value("--dt"));
        } else if (arg == "--sweep") {
            options.sweep = true;
        } else {
            throw std::runtime_error("Unknown option: " + arg);
        }
    }

    if (options.n < 1) throw std::runtime_error("N must be positive.");
    if (options.steps < 1) throw std::runtime_error("Steps must be positive.");
    if (options.block_size < 1 || options.block_size > 1024)
        throw std::runtime_error("Block size must be between 1 and 1024.");
    if (options.dt <= 0.0f) throw std::runtime_error("dt must be positive.");
    if (options.mode != "all" && options.mode != "cpu" &&
        options.mode != "naive" && options.mode != "optimized") {
        throw std::runtime_error("Mode must be all, cpu, naive or optimized.");
    }
    return options;
}

Particles make_initial_particles(int n) {
    Particles particles;
    particles.resize(static_cast<std::size_t>(n));

    // Deterministic two-cluster initial condition. Units are normalized;
    // the two groups move toward one another to create an illustrative encounter.
    std::mt19937 generator(2026);
    std::normal_distribution<float> position_noise(0.0f, 0.16f);
    std::normal_distribution<float> velocity_noise(0.0f, 0.012f);

    for (int i = 0; i < n; ++i) {
        const bool left_cluster = i < n / 2;
        const float center_x = left_cluster ? -0.9f : 0.9f;
        const float center_y = left_cluster ? -0.08f : 0.08f;
        particles.x[i] = center_x + position_noise(generator);
        particles.y[i] = center_y + position_noise(generator);
        particles.vx[i] = (left_cluster ? 0.14f : -0.14f) + velocity_noise(generator);
        particles.vy[i] = (left_cluster ? 0.025f : -0.025f) + velocity_noise(generator);
        particles.mass[i] = 1.0f / static_cast<float>(n);
    }
    return particles;
}

inline void calculate_acceleration_cpu(const Particles& input, int i,
                                       const SimulationParameters& parameters,
                                       float& ax, float& ay) {
    ax = 0.0f;
    ay = 0.0f;
    const float xi = input.x[i];
    const float yi = input.y[i];
    const float eps2 = parameters.softening * parameters.softening;

    for (int j = 0; j < static_cast<int>(input.size()); ++j) {
        if (j == i) continue;
        const float dx = input.x[j] - xi;
        const float dy = input.y[j] - yi;
        const float r2 = dx * dx + dy * dy + eps2;
        const float inv_r = 1.0f / std::sqrt(r2);
        const float inv_r3 = inv_r * inv_r * inv_r;
        const float scale = parameters.gravitational_constant * input.mass[j] * inv_r3;
        ax += scale * dx;
        ay += scale * dy;
    }
}

void write_frame(std::ofstream& output, const Particles& particles, int step) {
    for (std::size_t i = 0; i < particles.size(); ++i) {
        output << step << ',' << i << ',' << particles.x[i] << ','
               << particles.y[i] << ',' << particles.mass[i] << '\n';
    }
}

Particles run_cpu(const Particles& initial, int steps,
                  const SimulationParameters& parameters,
                  const std::string& frames_path, float& elapsed_ms) {
    Particles current = initial;
    Particles next;
    next.resize(initial.size());

    std::ofstream frames;
    if (!frames_path.empty()) {
        frames.open(frames_path);
        if (!frames) throw std::runtime_error("Could not open frame output: " + frames_path);
        frames << "step,id,x,y,mass\n";
        frames << std::setprecision(9);
        write_frame(frames, current, 0);
    }

    const auto start = std::chrono::steady_clock::now();
    for (int step = 1; step <= steps; ++step) {
        for (int i = 0; i < static_cast<int>(current.size()); ++i) {
            float ax = 0.0f;
            float ay = 0.0f;
            calculate_acceleration_cpu(current, i, parameters, ax, ay);

            // Semi-implicit Euler: update velocity first, then position.
            next.vx[i] = current.vx[i] + ax * parameters.time_step;
            next.vy[i] = current.vy[i] + ay * parameters.time_step;
            next.x[i] = current.x[i] + next.vx[i] * parameters.time_step;
            next.y[i] = current.y[i] + next.vy[i] * parameters.time_step;
            next.mass[i] = current.mass[i];
        }
        current.x.swap(next.x);
        current.y.swap(next.y);
        current.vx.swap(next.vx);
        current.vy.swap(next.vy);
        current.mass.swap(next.mass);
        if (frames.is_open()) write_frame(frames, current, step);
    }
    const auto stop = std::chrono::steady_clock::now();
    elapsed_ms = std::chrono::duration<float, std::milli>(stop - start).count();
    return current;
}

__device__ __forceinline__ void pair_acceleration(float xi, float yi,
                                                   float xj, float yj, float mj,
                                                   float eps2, float gravitational_constant,
                                                   float& ax, float& ay) {
    const float dx = xj - xi;
    const float dy = yj - yi;
    const float r2 = dx * dx + dy * dy + eps2;
    const float inv_r = 1.0f / sqrtf(r2);
    const float inv_r3 = inv_r * inv_r * inv_r;
    const float scale = gravitational_constant * mj * inv_r3;
    ax += scale * dx;
    ay += scale * dy;
}

__global__ void nbody_naive_kernel(
    int n, float dt, float gravitational_constant, float eps2,
    const float* x, const float* y, const float* vx, const float* vy, const float* mass,
    float* next_x, float* next_y, float* next_vx, float* next_vy) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    const float xi = x[i];
    const float yi = y[i];
    float ax = 0.0f;
    float ay = 0.0f;

    for (int j = 0; j < n; ++j) {
        if (j == i) continue;
        pair_acceleration(xi, yi, x[j], y[j], mass[j], eps2,
                          gravitational_constant, ax, ay);
    }

    const float new_vx = vx[i] + ax * dt;
    const float new_vy = vy[i] + ay * dt;
    next_vx[i] = new_vx;
    next_vy[i] = new_vy;
    next_x[i] = xi + new_vx * dt;
    next_y[i] = yi + new_vy * dt;
}

__global__ void nbody_tiled_kernel(
    int n, float dt, float gravitational_constant, float eps2,
    const float* x, const float* y, const float* vx, const float* vy, const float* mass,
    float* next_x, float* next_y, float* next_vx, float* next_vy) {
    extern __shared__ float shared[];
    float* tile_x = shared;
    float* tile_y = tile_x + blockDim.x;
    float* tile_mass = tile_y + blockDim.x;

    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const bool active = (i < n);
    const float xi = active ? x[i] : 0.0f;
    const float yi = active ? y[i] : 0.0f;
    float ax = 0.0f;
    float ay = 0.0f;

    // All threads, including out-of-range lanes in the final block, must
    // participate in both barriers to avoid deadlock.
    for (int tile_start = 0; tile_start < n; tile_start += blockDim.x) {
        const int source = tile_start + threadIdx.x;
        if (source < n) {
            tile_x[threadIdx.x] = x[source];
            tile_y[threadIdx.x] = y[source];
            tile_mass[threadIdx.x] = mass[source];
        } else {
            tile_x[threadIdx.x] = 0.0f;
            tile_y[threadIdx.x] = 0.0f;
            tile_mass[threadIdx.x] = 0.0f;
        }
        __syncthreads();

        const int tile_count = min(static_cast<int>(blockDim.x), n - tile_start);
        if (active) {
            for (int k = 0; k < tile_count; ++k) {
                const int j = tile_start + k;
                if (j == i) continue;
                pair_acceleration(xi, yi, tile_x[k], tile_y[k], tile_mass[k],
                                  eps2, gravitational_constant, ax, ay);
            }
        }
        __syncthreads(); // Do not overwrite the tile until every lane is done.
    }

    if (active) {
        const float new_vx = vx[i] + ax * dt;
        const float new_vy = vy[i] + ay * dt;
        next_vx[i] = new_vx;
        next_vy[i] = new_vy;
        next_x[i] = xi + new_vx * dt;
        next_y[i] = yi + new_vy * dt;
    }
}

TimedParticles run_gpu(const Particles& initial, int steps,
                       const SimulationParameters& parameters,
                       int block_size, bool optimized) {
    const int n = static_cast<int>(initial.size());
    const std::size_t bytes = static_cast<std::size_t>(n) * sizeof(float);
    float *d_x_a = nullptr, *d_x_b = nullptr;
    float *d_y_a = nullptr, *d_y_b = nullptr;
    float *d_vx_a = nullptr, *d_vx_b = nullptr;
    float *d_vy_a = nullptr, *d_vy_b = nullptr;
    float* d_mass = nullptr;

    auto allocate = [&](float** pointer) { CUDA_CHECK(cudaMalloc(pointer, bytes)); };
    allocate(&d_x_a); allocate(&d_x_b);
    allocate(&d_y_a); allocate(&d_y_b);
    allocate(&d_vx_a); allocate(&d_vx_b);
    allocate(&d_vy_a); allocate(&d_vy_b);
    allocate(&d_mass);

    try {
        CUDA_CHECK(cudaMemcpy(d_x_a, initial.x.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_y_a, initial.y.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vx_a, initial.vx.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vy_a, initial.vy.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_mass, initial.mass.data(), bytes, cudaMemcpyHostToDevice));

        cudaEvent_t start_event{}, stop_event{};
        CUDA_CHECK(cudaEventCreate(&start_event));
        CUDA_CHECK(cudaEventCreate(&stop_event));
        const int grid_size = (n + block_size - 1) / block_size;
        const std::size_t shared_bytes = static_cast<std::size_t>(3 * block_size) * sizeof(float);

        float* x_in = d_x_a; float* x_out = d_x_b;
        float* y_in = d_y_a; float* y_out = d_y_b;
        float* vx_in = d_vx_a; float* vx_out = d_vx_b;
        float* vy_in = d_vy_a; float* vy_out = d_vy_b;

        NBODY_NVTX_PUSH(optimized ? "optimized_tiled_simulation" : "naive_simulation");
        CUDA_CHECK(cudaEventRecord(start_event));
        for (int step = 0; step < steps; ++step) {
            if (optimized) {
                nbody_tiled_kernel<<<grid_size, block_size, shared_bytes>>>(
                    n, parameters.time_step, parameters.gravitational_constant,
                    parameters.softening * parameters.softening,
                    x_in, y_in, vx_in, vy_in, d_mass,
                    x_out, y_out, vx_out, vy_out);
            } else {
                nbody_naive_kernel<<<grid_size, block_size>>>(
                    n, parameters.time_step, parameters.gravitational_constant,
                    parameters.softening * parameters.softening,
                    x_in, y_in, vx_in, vy_in, d_mass,
                    x_out, y_out, vx_out, vy_out);
            }
            CUDA_CHECK(cudaGetLastError());
            std::swap(x_in, x_out);
            std::swap(y_in, y_out);
            std::swap(vx_in, vx_out);
            std::swap(vy_in, vy_out);
        }
        CUDA_CHECK(cudaEventRecord(stop_event));
        CUDA_CHECK(cudaEventSynchronize(stop_event));
        NBODY_NVTX_POP();

        float elapsed_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start_event, stop_event));

        TimedParticles result;
        result.particles.resize(initial.size());
        CUDA_CHECK(cudaMemcpy(result.particles.x.data(), x_in, bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(result.particles.y.data(), y_in, bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(result.particles.vx.data(), vx_in, bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(result.particles.vy.data(), vy_in, bytes, cudaMemcpyDeviceToHost));
        result.particles.mass = initial.mass;
        result.kernel_ms = elapsed_ms;

        CUDA_CHECK(cudaEventDestroy(start_event));
        CUDA_CHECK(cudaEventDestroy(stop_event));
        cudaFree(d_x_a); cudaFree(d_x_b);
        cudaFree(d_y_a); cudaFree(d_y_b);
        cudaFree(d_vx_a); cudaFree(d_vx_b);
        cudaFree(d_vy_a); cudaFree(d_vy_b);
        cudaFree(d_mass);
        return result;
    } catch (...) {
        cudaFree(d_x_a); cudaFree(d_x_b);
        cudaFree(d_y_a); cudaFree(d_y_b);
        cudaFree(d_vx_a); cudaFree(d_vx_b);
        cudaFree(d_vy_a); cudaFree(d_vy_b);
        cudaFree(d_mass);
        throw;
    }
}

ErrorMetrics compare_particles(const Particles& reference, const Particles& candidate) {
    ErrorMetrics metrics;
    const std::vector<const std::vector<float>*> refs = {
        &reference.x, &reference.y, &reference.vx, &reference.vy};
    const std::vector<const std::vector<float>*> values = {
        &candidate.x, &candidate.y, &candidate.vx, &candidate.vy};

    for (std::size_t field = 0; field < refs.size(); ++field) {
        for (std::size_t i = 0; i < refs[field]->size(); ++i) {
            const float ref = (*refs[field])[i];
            const float value = (*values[field])[i];
            const float diff = std::fabs(value - ref);
            metrics.max_absolute = std::max(metrics.max_absolute, diff);
            metrics.max_reference_magnitude =
                std::max(metrics.max_reference_magnitude, std::fabs(ref));
            metrics.max_component_relative = std::max(
                metrics.max_component_relative, diff / std::max(std::fabs(ref), 1.0e-6f));
        }
    }
    const float allowed = kAbsoluteTolerance +
                          kRelativeTolerance * metrics.max_reference_magnitude;
    metrics.passed = metrics.max_absolute <= allowed;
    return metrics;
}

void ensure_csv_header(const std::string& path) {
    std::ifstream existing(path);
    if (existing.good()) return;
    std::ofstream output(path);
    if (!output) throw std::runtime_error("Could not open CSV output: " + path);
    output << "N,steps,implementation,block_size,runtime_ms,speedup,gflops,"
              "max_abs_error,max_component_relative_error,verified\n";
}

void append_csv(const std::string& path, int n, int steps,
                const std::string& implementation, int block_size,
                float runtime_ms, float cpu_ms, const ErrorMetrics* error) {
    if (path.empty()) return;
    ensure_csv_header(path);
    std::ofstream output(path, std::ios::app);
    if (!output) throw std::runtime_error("Could not append CSV output: " + path);

    const double interactions = static_cast<double>(n) * static_cast<double>(n - 1) * steps;
    const double gflops = runtime_ms > 0.0f
        ? interactions * kEstimatedFlopsPerPair / (static_cast<double>(runtime_ms) * 1.0e6)
        : 0.0;
    const double speedup = runtime_ms > 0.0f && cpu_ms > 0.0f ? cpu_ms / runtime_ms : 0.0;
    output << n << ',' << steps << ',' << implementation << ',' << block_size << ','
           << runtime_ms << ',' << speedup << ',' << gflops << ',';
    if (error) {
        output << error->max_absolute << ',' << error->max_component_relative << ','
               << (error->passed ? "true" : "false");
    } else {
        output << ",,true";
    }
    output << '\n';
}

void print_gpu_result(const std::string& label, const TimedParticles& gpu,
                      const Particles& cpu, int n, int steps, float cpu_ms,
                      const ErrorMetrics& error, int block_size,
                      const std::string& csv_path) {
    const double interactions = static_cast<double>(n) * static_cast<double>(n - 1) * steps;
    const double gflops = interactions * kEstimatedFlopsPerPair /
                          (static_cast<double>(gpu.kernel_ms) * 1.0e6);
    std::cout << std::left << std::setw(11) << label
              << " | kernel " << std::right << std::setw(10) << gpu.kernel_ms << " ms"
              << " | speedup " << std::setw(9) << (cpu_ms / gpu.kernel_ms) << "x"
              << " | est. " << std::setw(9) << gflops << " GFLOP/s"
              << " | max abs err " << error.max_absolute
              << " | " << (error.passed ? "PASS" : "CHECK") << '\n';
    append_csv(csv_path, n, steps, label, block_size, gpu.kernel_ms, cpu_ms, &error);
}

void run_case(int n, int steps, const Options& options,
              const std::vector<int>& block_sizes, bool write_frames) {
    std::cout << "\n=== N=" << n << ", steps=" << steps << " ===\n";
    const Particles initial = make_initial_particles(n);
    SimulationParameters parameters;
    parameters.time_step = options.dt;

    float cpu_ms = 0.0f;
    Particles cpu_final;
    if (options.mode == "all" || options.mode == "cpu" ||
        options.mode == "naive" || options.mode == "optimized") {
        const std::string frame_path = write_frames ? options.frames_path : std::string{};
        cpu_final = run_cpu(initial, steps, parameters, frame_path, cpu_ms);
        std::cout << std::left << std::setw(11) << "CPU" << " | runtime "
                  << std::right << std::setw(10) << cpu_ms << " ms\n";
        append_csv(options.csv_path, n, steps, "cpu", 0, cpu_ms, cpu_ms, nullptr);
    }
    if (options.mode == "cpu") return;

    for (const int block_size : block_sizes) {
        if (options.mode == "all" || options.mode == "naive") {
            const TimedParticles naive = run_gpu(initial, steps, parameters, block_size, false);
            const ErrorMetrics error = compare_particles(cpu_final, naive.particles);
            print_gpu_result("naive_gpu", naive, cpu_final, n, steps, cpu_ms,
                             error, block_size, options.csv_path);
        }
        if (options.mode == "all" || options.mode == "optimized") {
            const TimedParticles optimized = run_gpu(initial, steps, parameters, block_size, true);
            const ErrorMetrics error = compare_particles(cpu_final, optimized.particles);
            print_gpu_result("optimized_gpu", optimized, cpu_final, n, steps, cpu_ms,
                             error, block_size, options.csv_path);
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        const Options options = parse_options(argc, argv);
        if (!options.csv_path.empty()) ensure_csv_header(options.csv_path);

        if (options.sweep) {
            const std::vector<int> particle_counts = {
                1024, 2048, 4096, 8192, 16384, 32768, 65536};
            const std::vector<int> block_sizes = {128, 256, 512};
            for (const int n : particle_counts) {
                run_case(n, options.steps, options, block_sizes, false);
            }
        } else {
            run_case(options.n, options.steps, options, {options.block_size},
                     !options.frames_path.empty());
        }

        std::cout << "\nDone. Remember: timings are measurements from your GPU/CPU, "
                     "not portable constants.\n";
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << "Error: " << exception.what() << '\n';
        return 1;
    }
}
