#include "sampling.hpp"
#include <algorithm>
#include <cassert>
#include <set>

using namespace frametag;

static Frame solid(double seconds, uint8_t gray) {
    Image image{32, 32, std::vector<uint8_t>(32 * 32 * 4, gray)};
    for (size_t i = 3; i < image.pixels.size(); i += 4) image.pixels[i] = 255;
    return {std::move(image), seconds};
}

static void checkBudget(double duration, size_t primary, size_t secondary) {
    Sampler sampler;
    // More distinct shots than the sampler's working buffer.
    for (int i = 0; i < 120; ++i) {
        auto shot = solid((i + 0.5) * duration / 120, (i % 16) * 16);
        for (size_t p = 1; p < shot.image.pixels.size(); p += 4)
            shot.image.pixels[p] = (i / 16) * 16;
        sampler.consider(std::move(shot));
    }
    auto result = sampler.finish(duration);
    assert(result.primary.size() == primary);
    assert(result.secondary.size() == secondary);
    std::set<double> times;
    for (const auto* batch : {&result.primary, &result.secondary}) {
        assert(std::is_sorted(batch->begin(), batch->end(),
                              [](auto& a, auto& b) { return a.seconds < b.seconds; }));
        for (const auto& frame : *batch) {
            assert(frame.seconds >= 0 && frame.seconds < duration);
            assert(times.insert(frame.seconds).second);
        }
    }
    if (secondary) {
        assert(*times.begin() < duration / 4);
        assert(*times.rbegin() > duration * 3 / 4);
    }
}

static void sampling() {
    checkBudget(1, 1, 0);
    checkBudget(6, 2, 6);
    checkBudget(60, 5, 15);
    checkBudget(180, 12, 36);
    checkBudget(1500, 12, 36);

    Sampler slides;
    for (int i = 0; i < 60; ++i) slides.consider(solid(i, (i / 10) * 30));
    auto clip = slides.finish(60);
    assert(clip.primary.size() == 5 && clip.secondary.size() == 1);
}

static void deduplication() {
    Sampler still;
    for (int i = 0; i < 180; ++i) still.consider(solid(i, 100));
    auto clip = still.finish(180);
    assert(clip.primary.size() == 1 && clip.secondary.empty());

    Sampler drift;
    drift.consider(solid(0, 100));
    drift.consider(solid(1, 102));  // Within 1% of the retained frame.
    drift.consider(solid(2, 104));  // Cumulative change must survive.
    drift.consider(solid(3, 100));  // Nonconsecutive repeat.
    clip = drift.finish(6);
    assert(clip.primary.size() == 2 && clip.secondary.empty());
    assert(clip.primary[0].seconds == 0 && clip.primary[1].seconds == 2);

    Sampler changes;
    changes.consider(solid(0, 100));
    auto pixel = solid(1, 100);
    pixel.image.pixels[0] += 17;  // Outside the preview grid.
    changes.consider(std::move(pixel));
    auto tile = solid(2, 100);
    for (int y = 0; y < 16; ++y)
        for (int x = 0; x < 16; ++x)
            for (int c = 0; c < 3; ++c)
                tile.image.pixels[4 * (y * 32 + x) + c] += 3;
    changes.consider(std::move(tile));
    clip = changes.finish(6);
    assert(clip.primary.size() + clip.secondary.size() == 3);
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    std::string_view test = argv[1];
    if (test == "sampling") sampling();
    else if (test == "deduplication") deduplication();
    else return 2;
}
