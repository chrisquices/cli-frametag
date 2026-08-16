#pragma once
#include "media.hpp"
#include <functional>

namespace frametag {
enum class Family { PixAI, WD };

struct Model {
    Family family;
    const char* name;
    const char* vocabulary;
    const char* input;
    const char* output;
    size_t size;
    size_t tags;
};

inline constexpr Model pixai{Family::PixAI, "pixai", "pixai_tags", "pixel_values", "logits", 1008, 30877};
inline constexpr Model wd{Family::WD, "wd", "wd_tags", "input", "output", 448, 10861};

struct Prediction {
    std::vector<float> scores;
    double setupSeconds, inferenceSeconds;
    int dispatches;
    double gpuSeconds;
};

Prediction predict(const Model& model, std::span<const Frame> frames, bool gpu,
                   const std::function<void(size_t)>& onFrame);
}
