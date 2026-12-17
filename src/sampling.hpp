#pragma once
#include "media.hpp"
#include <array>

namespace frametag {
class Sampler {
public:
    static constexpr double fullBudgetSeconds=180;
    static constexpr size_t maxPrimary=12, secondaryRatio=3;
    static constexpr size_t maxSamples=maxPrimary*(1+secondaryRatio);

    void consider(Frame frame);
    Video finish(double duration);
private:
    struct Shot {
        Frame frame;
        double last;
        std::array<uint8_t, 16*16*3> preview;
        double center() const { return (frame.seconds+last)/2; }
    };
    std::vector<Shot> shots;
    size_t probes=0;
    bool contiguous=false;

    static bool duplicate(const Shot& a, const Shot& b);
    Frame removeLeastDistinct(double duration, bool scanning);
};
}
