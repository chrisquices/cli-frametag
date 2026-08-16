#include "projections.hpp"
#import <Accelerate/Accelerate.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <stdexcept>

namespace frametag {
bool hasGPU() {
    @autoreleasepool { return MTLCreateSystemDefaultDevice() != nil; }
}

namespace {
struct Device {
    ProjectionOps& stats;
    Bytes weights;
    id<MTLCommandQueue> queue = nil;

    Device(ProjectionOps& stats, Bytes weights, bool gpu): stats(stats), weights(weights) {
        if (weights.empty()) throw std::runtime_error("Missing embedded projection weights. Rebuild the executable.");
        if (gpu) {
            queue = [MTLCreateSystemDefaultDevice() newCommandQueue];
            if (!queue) throw std::runtime_error("No Metal device. Use FRAMETAG_DEVICE=cpu.");
        }
    }
};

struct Projection {
    Device& device;
    size_t k, n, width;
    const uint8_t* weight;

    Projection(Device& d, Ort::ConstKernelInfo info, size_t width): device(d), width(width) {
        k = info.GetAttribute<int64_t>("rows");
        n = info.GetAttribute<int64_t>("columns");
        const size_t offset = info.GetAttribute<int64_t>("offset");
        if (!k || !n || offset%16384 || d.weights.size()%16384 || offset > d.weights.size() ||
            (d.weights.size()-offset)/width/k < n)
            throw std::runtime_error("Invalid embedded weight extent. Rebuild from the verified model files.");
        weight = d.weights.data() + offset;
    }

    void cpu(size_t m, const void* a, void* out) const {
        auto matrix = [&](const void* ptr, size_t rows, size_t columns) {
            BNNSNDArrayDescriptor d{};
            d.layout = BNNSDataLayout2DFirstMajor;
            d.size[0] = rows;
            d.size[1] = columns;
            d.data_type = width == 2 ? BNNSDataTypeFloat16 : BNNSDataTypeFloat32;
            d.data = const_cast<void*>(ptr);
            return d;
        };
        auto left = matrix(a,m,k), right = matrix(weight,k,n), dest = matrix(out,m,n);
        if (BNNSMatMul(false,false,1,&left,&right,&dest,nullptr,nullptr))
            throw std::runtime_error("Accelerate could not multiply the activation and weight tensors.");
    }

    void metal(size_t m, const void* a, void* out) const {
        @autoreleasepool {
            id<MTLDevice> gpu = device.queue.device;
            const size_t bytes = k*n*width, outputSize = m*n*width;
            // The signed operand is page aligned and read-only. Commands finish
            // before any of the activation, result or weight buffers are released.
            auto b = [gpu newBufferWithBytesNoCopy:const_cast<uint8_t*>(weight)
                length:(bytes+16383)&~size_t(16383) options:MTLResourceStorageModeShared deallocator:nil];
            if (!b) b = [gpu newBufferWithBytes:weight length:bytes options:MTLResourceStorageModeShared];
            auto x = [gpu newBufferWithBytes:a length:m*k*width options:MTLResourceStorageModeShared];
            auto y = [gpu newBufferWithLength:outputSize options:MTLResourceStorageModeShared];
            auto command = [device.queue commandBuffer];
            if (!x || !y || !b || !command)
                throw std::runtime_error("Metal could not allocate matrix buffers. Close memory-heavy apps or run on CPU.");
            auto matrix = [&](id<MTLBuffer> buffer, size_t rows, size_t columns) {
                auto desc = [MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:columns
                    rowBytes:columns*width dataType:width==2 ? MPSDataTypeFloat16 : MPSDataTypeFloat32];
                return [[MPSMatrix alloc] initWithBuffer:buffer descriptor:desc];
            };
            auto op = [[MPSMatrixMultiplication alloc] initWithDevice:gpu transposeLeft:NO transposeRight:NO
                resultRows:m resultColumns:n interiorColumns:k alpha:1 beta:0];
            if (!op) throw std::runtime_error("Metal matrix multiplication is unavailable. Run on CPU.");
            [op encodeToCommandBuffer:command leftMatrix:matrix(x,m,k) rightMatrix:matrix(b,k,n)
                         resultMatrix:matrix(y,m,n)];
            [command commit];
            [command waitUntilCompleted];
            if (command.status != MTLCommandBufferStatusCompleted) {
                const char* reason = command.error.localizedDescription.UTF8String;
                throw std::runtime_error(std::string("Metal multiplication failed. ")+(reason ? reason : "Retry on CPU."));
            }
            device.stats.dispatches++;
            device.stats.gpuSeconds += command.GPUEndTime - command.GPUStartTime;
            memcpy(out, y.contents, outputSize);
        }
    }

    OrtStatusPtr ComputeV2(OrtKernelContext* context) noexcept {
        try {
            Ort::KernelContext ctx(context);
            auto input = ctx.GetInput(0);
            auto info = input.GetTensorTypeAndShapeInfo();
            auto shape = info.GetShape();
            if (shape.size()<2 || shape.back()!=static_cast<int64_t>(k))
                throw std::runtime_error("Projection input shape does not match the embedded matrix.");
            size_t m = info.GetElementCount()/k;
            shape.back() = n;
            auto output = ctx.GetOutput(0,shape);
            auto x = input.GetTensorRawData();
            auto y = output.GetTensorMutableRawData();
            if (device.queue) metal(m,x,y);
            else cpu(m,x,y);
            return nullptr;
        } catch (const std::exception& e) { return Ort::Status(e).release(); }
    }
};

struct LinearOp : Ort::CustomOpBase<LinearOp, Projection, true> {
    Device& device;
    ONNXTensorElementDataType type;
    LinearOp(Device& device, ONNXTensorElementDataType type): device(device), type(type) {}
    const char* GetName() const { return type==ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 ? "Project16" : "Project32"; }
    size_t GetInputTypeCount() const { return 1; }
    size_t GetOutputTypeCount() const { return 1; }
    ONNXTensorElementDataType GetInputType(size_t) const { return type; }
    ONNXTensorElementDataType GetOutputType(size_t) const { return type; }
    OrtStatusPtr CreateKernelV2(const OrtApi&, const OrtKernelInfo* info, void** kernel) const noexcept {
        try {
            *kernel = new Projection(device,Ort::ConstKernelInfo(info),type==ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 ? 2 : 4);
            return nullptr;
        } catch (const std::exception& e) { return Ort::Status(e).release(); }
    }
};
}

struct ProjectionOps::Impl {
    Device device;
    LinearOp fp16{device,ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16};
    LinearOp fp32{device,ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT};
    Ort::CustomOpDomain domain{"frametag"};
    Impl(ProjectionOps& owner, Ort::SessionOptions& options, Bytes weights, bool gpu): device(owner,weights,gpu) {
        domain.Add(&fp16);
        domain.Add(&fp32);
        options.Add(domain);
    }
};

ProjectionOps::ProjectionOps(Ort::SessionOptions& options, Bytes weights, bool gpu)
    : impl(std::make_unique<Impl>(*this,options,weights,gpu)) {}
ProjectionOps::~ProjectionOps() = default;
}
