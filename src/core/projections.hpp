#pragma once
#include "media.hpp"
#include <onnxruntime_cxx_api.h>
#include <memory>

namespace frametag {
// The domain and its mapped operands must outlive each ONNX session.
struct ProjectionOps {
    ProjectionOps(Ort::SessionOptions& options, Bytes weights, bool gpu);
    ~ProjectionOps();
    int dispatches = 0;
    double gpuSeconds = 0;
private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
}
