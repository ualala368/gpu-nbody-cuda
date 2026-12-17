#pragma once

#include <vector>

struct Particles {
    std::vector<float> x;
    std::vector<float> y;
    std::vector<float> vx;
    std::vector<float> vy;
    std::vector<float> mass;

    void resize(std::size_t n) {
        x.resize(n);
        y.resize(n);
        vx.resize(n);
        vy.resize(n);
        mass.resize(n);
    }

    std::size_t size() const { return x.size(); }
};

struct SimulationParameters {
    float gravitational_constant = 1.0f;
    float softening = 1.0e-3f;
    float time_step = 1.0e-3f;
};
