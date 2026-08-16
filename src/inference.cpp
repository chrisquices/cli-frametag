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

// Scores are merged per column before vocabulary lookup. For a fixed model
// threshold this is equivalent to filtering each frame and taking the maximum.
static void accumulate(const Model& model, const Ort::Value& result, std::vector<float>& scores) {
    auto info=result.GetTensorTypeAndShapeInfo();
    if (info.GetElementCount()!=model.tags)
        throw std::runtime_error("Output count does not match the embedded vocabulary. Rebuild with matching model files.");
    const auto dtype=info.GetElementType();
    if (dtype!=ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT && dtype!=ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16)
        throw std::runtime_error("Unexpected ONNX output precision. Use the supplied float or half-precision export.");
    const auto* fp32 = dtype==ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ? result.GetTensorData<float>() : nullptr;
    const auto* fp16 = fp32 ? nullptr : result.GetTensorData<Ort::Float16_t>();
    for (size_t i=0;i<model.tags;++i) {
        float value=fp32 ? fp32[i] : fp16[i].ToFloat();
        // WD's fused sigmoid can undershoot zero by a fraction of an FP32 ulp at 1.
        if (!std::isfinite(value) || (model.family==Family::WD && (value < -1e-6f || value > 1.f+1e-6f)))
            throw std::runtime_error("Invalid score "+std::to_string(value)+" at index "+std::to_string(i)+". Check model precision and execution provider.");
        float score=model.family==Family::WD ? std::clamp(value,0.f,1.f) : 1.f/(1.f+std::exp(-value));
        scores[i]=std::max(scores[i],score);
    }
}

Prediction predict(const Model& model, std::span<const Frame> frames, bool gpu,
                   const std::function<void(size_t)>& onFrame) {
    auto start=Clock::now();
    Ort::Env env(ORT_LOGGING_LEVEL_ERROR, "frametag");
    env.DisableTelemetryEvents();
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(computeThreads());
    options.SetInterOpNumThreads(1);
    options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    options.AddConfigEntry("session.intra_op.allow_spinning", "0");
    options.DisableCpuMemArena();
    options.DisableMemPattern();
    Ort::ThrowOnError(Ort::GetApi().AddFreeDimensionOverrideByName(options, "batch_size", 1));
    Resource file(model.name);
    Resource weights(std::string(model.name)+"_weights");
    ProjectionOps ops(options,weights.bytes,gpu);
    Ort::Session session(env, file.bytes.data(), file.bytes.size(), options);
    int64_t n=static_cast<int64_t>(model.size);
    const std::array<int64_t,4> shape=model.family==Family::WD ?
        std::array<int64_t,4>{1,n,n,3} : std::array<int64_t,4>{1,3,n,n};
    const auto memory=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
    Prediction result{};
    result.scores.resize(model.tags);
    result.setupSeconds=std::chrono::duration<double>(Clock::now()-start).count();
    for (size_t i=0; i<frames.size(); ++i) {
        onFrame(i);
        auto data=prepare(model,frames[i].image);
        auto input=Ort::Value::CreateTensor<float>(memory,data.data(),data.size(),shape.data(),shape.size());
        auto ready=Clock::now();
        auto values=session.Run(Ort::RunOptions{nullptr}, &model.input, &input, 1, &model.output, 1);
        result.inferenceSeconds+=std::chrono::duration<double>(Clock::now()-ready).count();
        if (gpu && ops.dispatches==result.dispatches)
            throw std::runtime_error("Metal did not execute any projections. Use FRAMETAG_DEVICE=cpu.");
        result.dispatches=ops.dispatches;
        result.gpuSeconds=ops.gpuSeconds;
        accumulate(model,values.at(0),result.scores);
    }
    return result;
}
}
