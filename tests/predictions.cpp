// Stand in for media decoding, embedded resources and inference. The production
// CLI still parses options, applies both thresholds, merges scores and writes JSON.
#include "inference.hpp"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <future>
#include <mutex>
#include <stdexcept>

namespace frametag {
static std::promise<void> nextImage;
static std::atomic<unsigned> liveWD{0};

bool hasGPU() { return false; }
std::optional<uint64_t> availableBytes() {
    const char* value=std::getenv("FRAMETAG_TEST_AVAILABLE_MIB");
    if (!value) return 16ULL*1024*1024*1024;
    if (std::string_view(value)=="unknown") return std::nullopt;
    return std::stoull(value)*1024*1024;
}
uint64_t peakBytes() { return 0; }

std::optional<Image> readImage(const std::filesystem::path& file) {
    if (liveWD) throw std::runtime_error("WD session retained after the previous video");
    if (file.extension()==".mp4") return std::nullopt;
    if (file.stem()=="corrupt") throw std::runtime_error("Incomplete image data");
    if (file.stem()=="signal") nextImage.set_value();
    auto marker=file.stem()=="bad-inference" ? 255 : file.stem()=="sky" ? 1 : 2;
    if (file.stem()=="wait") marker=7;
    return Image{1,1,{static_cast<uint8_t>(marker),0,0,255}};
}

Video readVideo(const std::filesystem::path& file, size_t) {
    Video clip;
    clip.primary.push_back({{1,1,{3,0,0,255}},0.25});
    clip.primary.push_back({{1,1,{4,0,0,255}},0.75});
    clip.secondary.push_back({{1,1,{5,0,0,255}},1.25});
    if (file.stem()=="paired" || file.stem()=="bad-wd")
        clip.secondary.push_back({{1,1,{6,0,0,255}},1.75});
    if (file.stem()=="bad-frame") clip.primary[0].image.pixels[0]=255;
    if (file.stem()=="bad-wd") clip.secondary[0].image.pixels[0]=255;
    clip.duration = 2;
    clip.probes = clip.primary.size()+clip.secondary.size();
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

struct Session::Impl {};
Session::Session(const Model& model, bool) : model(model) {
    if (model.family==Family::WD) ++liveWD;
}
Session::~Session() {
    if (model.family==Family::WD) --liveWD;
}

// The first prediction cannot complete until a different session enters the
// same model. A timeout turns a scheduling regression into a test failure.
static void requireOverlap(const Session& session) {
    static std::mutex mutex;
    static std::condition_variable ready;
    static const Session* waiting=nullptr;
    static unsigned pairs=0;
    std::unique_lock lock(mutex);
    if (waiting) {
        if (waiting==&session || waiting->model.family!=session.model.family)
            throw std::runtime_error("Expected independent sessions for the same model");
        waiting=nullptr;
        ++pairs;
        ready.notify_one();
    } else {
        waiting=&session;
        auto before=pairs;
        if (!ready.wait_for(lock,std::chrono::seconds(3),[&] { return pairs!=before; })) {
            waiting=nullptr;
            throw std::runtime_error("Predictions did not overlap");
        }
    }
}

Prediction Session::predict(const Image& image) {
    if (std::getenv("FRAMETAG_TEST_OVERLAP")) requireOverlap(*this);
    Prediction result{};
    auto marker=image.pixels.at(0);
    if (marker==7) {
        if (nextImage.get_future().wait_for(std::chrono::seconds(3))!=std::future_status::ready)
            throw std::runtime_error("Next image was not decoded during inference");
        marker=1;
    }
    if (marker==255) throw std::runtime_error("Invalid image tensor");
    if (model.family==Family::PixAI && marker==3)
        result.scores={0.75f,0.875f,0,0.5f,0,0.49f,0.75f};
    else if (model.family==Family::PixAI && marker==4)
        result.scores={0.5f,0.25f,0.625f,0,0.5625f,0,0};
    else if (model.family==Family::WD && marker==5)
        result.scores={0.8125f,0.9375f,0.8f,0.79f};
    else if (model.family==Family::WD && marker==6)
        result.scores={0.75f,0.875f,0.96875f,0.25f};
    else if (model.family==Family::PixAI && (marker==1 || marker==2))
        result.scores={marker==1 ? 1.f : 0.f,marker==2 ? 1.f : 0.f,0,0,0,0,0};
    else throw std::runtime_error("Frame sent to the wrong model");
    return result;
}
}
