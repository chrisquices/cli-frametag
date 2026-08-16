// Stand in for media decoding, embedded resources and inference. The production
// CLI still parses options, applies both thresholds, merges scores and writes JSON.
#include "inference.hpp"
#include <stdexcept>

namespace frametag {
bool hasGPU() { return false; }
uint64_t peakBytes() { return 0; }
std::optional<Image> readImage(const std::filesystem::path&) { return std::nullopt; }

Video readVideo(const std::filesystem::path&, size_t) {
    Video clip;
    clip.primary.push_back({{}, 0.25});
    clip.secondary.push_back({{}, 1.25});
    clip.duration = 2;
    clip.probes = 2;
    return clip;
}

Resource::Resource(std::string_view name) {
    std::string_view rows;
    if (name == pixai.vocabulary) {
        rows = "general\t\"sky\"\ngeneral\t\"water\"\ncharacter\t\"hero\"\n"
               "copyright\t\"series\"\nstyle\t\"artist\"\nmeta\t\"highres\"\n"
               "rating\t\"rating:g\"\n";
    } else if (name == wd.vocabulary) {
        rows = "general\t\"water\"\ngeneral\t\"sky\"\ngeneral\t\"pool\"\n"
               "general\t\"below_threshold\"\n";
    } else {
        throw std::runtime_error("Unexpected resource in synthetic prediction");
    }
    bytes = {reinterpret_cast<const uint8_t*>(rows.data()), rows.size()};
}

Resource::~Resource() = default;

Prediction predict(const Model& model, std::span<const Frame> frames, bool,
                   const std::function<void(size_t)>& onFrame) {
    onFrame(0);
    Prediction result{};
    if (model.family == Family::PixAI && frames.front().seconds == 0.25)
        result.scores = {0.75f, 0.875f, 0.625f, 0.5f, 0.5625f, 0.49f, 0.75f};
    else if (model.family == Family::WD && frames.front().seconds == 1.25)
        result.scores = {0.8125f, 0.9375f, 0.8f, 0.79f};
    else
        throw std::runtime_error("Frame sent to the wrong model");
    return result;
}
}
