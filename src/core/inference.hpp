#pragma once
#include "media.hpp"
#include <memory>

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
    double inferenceSeconds;
    int dispatches;
    double gpuSeconds;
};

class Session {
public:
    Session(const Model& model, bool gpu);
    ~Session();
    Prediction predict(const Image& image, std::stop_token stop);
    const Model& model;
private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
}
