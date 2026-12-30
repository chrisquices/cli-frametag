#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <stop_token>
#include <string_view>
#include <vector>

namespace frametag {
using Bytes = std::span<const uint8_t>;

struct Resource {
    explicit Resource(std::string_view name);
    Resource(const Resource&) = delete;
    Resource& operator=(const Resource&) = delete;
    ~Resource();
    Bytes bytes;
};

bool hasGPU();
unsigned computeThreads();
uint64_t peakBytes();

struct Image {
    size_t width, height;
    std::vector<uint8_t> pixels;  // contiguous sRGB, RGBA over white, oriented
};

struct Frame {
    Image image;
    double seconds;
};

struct Video {
    std::vector<Frame> primary, secondary;
    double duration = 0;
    size_t probes = 0, decoded = 0, seeks = 0, damaged = 0;
    bool retried = false;
};

std::optional<Image> readImage(const std::filesystem::path& file);
Video readVideo(const std::filesystem::path& file, size_t maxEdge, std::stop_token stop);
Image resize(const Image& original, size_t width, size_t height);
}
