#include "inference.hpp"
#include "projections.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace frametag {
using Clock = std::chrono::steady_clock;

static std::vector<float> prepare(const Model& model, const Image& image) {
    const size_t n = model.size;
    const bool wd = model.family == Family::WD;
    const auto extent = std::max(image.width, image.height);
    auto side = [&](size_t length) {
        return std::max<size_t>(1, (length*n + extent/2) / extent);
    };
    const auto w = side(image.width), h = side(image.height);
    auto rgb = resize(image, w, h);
    const auto left = (n-w)/2, top = (n-h)/2;
    std::vector<float> data(3*n*n, wd ? 255.f : -1.f);
    for (size_t y=0; y<h; ++y) {
        for (size_t x=0; x<w; ++x) {
            const auto i=(y+top)*n+x+left;
            const uint8_t* pixel=&rgb.pixels[4*(y*w+x)];
            for (size_t c=0; c<3; ++c) {
                if (wd) data[3*i+c] = pixel[2-c]; // BGR, 0..255, NHWC
                else data[c*n*n+i] = pixel[c]/127.5f-1.f;
            }
        }
    }
    return data;
}

static std::vector<float> readScores(const Model& model, const Ort::Value& result) {
    auto info=result.GetTensorTypeAndShapeInfo();
    auto shape=info.GetShape();
    if (shape.size()!=2 || shape[0]!=1 || shape[1]!=static_cast<int64_t>(model.tags))
        throw std::runtime_error("Output shape does not match the embedded vocabulary. Rebuild with matching model files.");
    const auto dtype=info.GetElementType();
    if (dtype!=ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT && dtype!=ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16)
        throw std::runtime_error("Unexpected ONNX output precision. Use the supplied float or half-precision export.");
    const auto* fp32 = dtype==ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ? result.GetTensorData<float>() : nullptr;
    const auto* fp16 = fp32 ? nullptr : result.GetTensorData<Ort::Float16_t>();
    std::vector<float> scores(model.tags);
    for (size_t i=0; i<model.tags; ++i) {
        float value=fp32 ? fp32[i] : fp16[i].ToFloat();
        // WD's fused sigmoid can undershoot zero by a fraction of an FP32 ulp at 1.
        if (!std::isfinite(value) || (model.family==Family::WD && (value < -1e-6f || value > 1.f+1e-6f)))
            throw std::runtime_error("Invalid score "+std::to_string(value)+" at index "+std::to_string(i)+". Check model precision and execution provider.");
        scores[i]=model.family==Family::WD ? std::clamp(value,0.f,1.f) : 1.f/(1.f+std::exp(-value));
    }
    return scores;
}

static Ort::Env& environment() {
    static Ort::Env env=[] {
        Ort::Env runtime{ORT_LOGGING_LEVEL_ERROR,"frametag"};
        runtime.DisableTelemetryEvents();
        return runtime;
    }();
    return env;
}

struct Session::Impl {
    Ort::Env& env=environment();
    Ort::SessionOptions options;
    Resource file, weights;
    ProjectionOps ops;
    Ort::Session session{nullptr};
    bool gpu;

    Impl(const Model& model, bool gpu)
        : file(model.name), weights(std::string(model.name)+"_weights"),
          ops(options,weights.bytes,gpu), gpu(gpu) {
        options.SetIntraOpNumThreads(computeThreads());
        options.SetInterOpNumThreads(1);
        options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
        options.AddConfigEntry("session.intra_op.allow_spinning", "0");
        options.DisableCpuMemArena();
        options.DisableMemPattern();
        session=Ort::Session(env,file.bytes.data(),file.bytes.size(),options);
    }
};

Session::Session(const Model& model, bool gpu)
    : model(model), impl(std::make_unique<Impl>(model,gpu)) {}
Session::~Session() = default;

Prediction Session::predict(const Image& image, std::stop_token stop) {
    if (stop.stop_requested()) throw std::runtime_error("Cancelled.");
    const auto n=static_cast<int64_t>(model.size);
    const std::array<int64_t,4> shape=model.family==Family::WD ?
        std::array<int64_t,4>{1,n,n,3} : std::array<int64_t,4>{1,3,n,n};
    auto data=prepare(model,image);
    const auto memory=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
    auto input=Ort::Value::CreateTensor<float>(memory,data.data(),data.size(),shape.data(),shape.size());
    const int dispatches=impl->ops.dispatches;
    const double gpuSeconds=impl->ops.gpuSeconds;
    const auto ready=Clock::now();
    Ort::RunOptions options;
    std::stop_callback cancel(stop,[&] {
        auto& api=Ort::GetApi();
        if (auto* error=api.RunOptionsSetTerminate(options)) api.ReleaseStatus(error);
    });
    auto values=impl->session.Run(options,&model.input,&input,1,&model.output,1);
    Prediction result{};
    result.inferenceSeconds=std::chrono::duration<double>(Clock::now()-ready).count();
    result.dispatches=impl->ops.dispatches-dispatches;
    result.gpuSeconds=impl->ops.gpuSeconds-gpuSeconds;
    if (impl->gpu && !result.dispatches)
        throw std::runtime_error("Metal did not execute any projections. Use FRAMETAG_DEVICE=cpu.");
    result.scores=readScores(model,values.at(0));
    return result;
}
}
