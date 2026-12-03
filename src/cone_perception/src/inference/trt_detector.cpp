#include "cone_perception/inference/trt_detector.hpp"

#include <NvInfer.h>

#include <algorithm>
#include <fstream>
#include <iostream>
#include <stdexcept>

#include "cone_perception/cuda_utils.hpp"
#include "cone_perception/inference/cuda_kernels.hpp"
#include "cone_perception/inference/postprocess.hpp"

namespace cone_perception {
namespace {

class TrtLogger final : public nvinfer1::ILogger {
 public:
  void log(Severity severity, const char* msg) noexcept override {
    if (severity <= Severity::kWARNING) std::cerr << "[TensorRT] " << msg << '\n';
  }
};

std::vector<char> readFile(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error("Cannot open TensorRT engine file: " + path);
  const auto size = static_cast<std::size_t>(f.tellg());
  std::vector<char> buf(size);
  f.seekg(0);
  f.read(buf.data(), static_cast<std::streamsize>(size));
  if (!f) throw std::runtime_error("Failed to read TensorRT engine file: " + path);
  return buf;
}

int findBinding(const nvinfer1::ICudaEngine& e, const std::string& name, bool want_input) {
  if (!name.empty()) {
    const int idx = e.getBindingIndex(name.c_str());
    if (idx >= 0 && e.bindingIsInput(idx) == want_input) return idx;
    std::cerr << "[TrtDetector] binding '" << name << "' not found, auto-detecting\n";
  }
  for (int i = 0; i < e.getNbBindings(); ++i) {
    if (e.bindingIsInput(i) == want_input) return i;
  }
  return -1;
}

}

struct TrtDetector::Impl {
  using Candidate = postprocess::Candidate;

  explicit Impl(const TrtDetectorConfig& c) : cfg(c), stream(true) {
    const std::vector<char> blob = readFile(cfg.engine_path);
    runtime.reset(nvinfer1::createInferRuntime(logger));
    if (!runtime) throw std::runtime_error("createInferRuntime failed");
    engine.reset(runtime->deserializeCudaEngine(blob.data(), blob.size()));
    if (!engine) {
      throw std::runtime_error(
          "Failed to deserialize engine. Engines are tied to the exact TensorRT version and GPU "
          "they were built on: rebuild with trtexec on this device.");
    }
    context.reset(engine->createExecutionContext());
    if (!context) throw std::runtime_error("createExecutionContext failed");

    if (engine->getNbBindings() != 2) {
      throw std::runtime_error("Expected exactly 1 input and 1 output binding (YOLOv8 export)");
    }
    in_idx = findBinding(*engine, cfg.input_name, true);
    out_idx = findBinding(*engine, cfg.output_name, false);
    if (in_idx < 0 || out_idx < 0) throw std::runtime_error("Could not resolve engine bindings");

    if (engine->getBindingDataType(in_idx) != nvinfer1::DataType::kFLOAT ||
        engine->getBindingDataType(out_idx) != nvinfer1::DataType::kFLOAT) {
      throw std::runtime_error("Only FP32 I/O engines are supported (do not use --inputIOFormats)");
    }
    const nvinfer1::Dims in_d = engine->getBindingDimensions(in_idx);
    const nvinfer1::Dims out_d = engine->getBindingDimensions(out_idx);
    if (in_d.nbDims != 4 || in_d.d[0] != 1 || in_d.d[1] != 3 || in_d.d[2] <= 0 || in_d.d[3] <= 0) {
      throw std::runtime_error("Input must be static [1,3,H,W]");
    }
    if (out_d.nbDims != 3 || out_d.d[0] != 1 || out_d.d[1] <= 4 || out_d.d[2] <= out_d.d[1]) {
      throw std::runtime_error("Output must be static [1, 4+nc, N] (channel-major)");
    }
    in_h = in_d.d[2];
    in_w = in_d.d[3];
    num_classes = out_d.d[1] - 4;
    num_anchors = out_d.d[2];

    d_input = DeviceBuffer<float>(static_cast<std::size_t>(3) * in_h * in_w);
    d_output = DeviceBuffer<float>(static_cast<std::size_t>(4 + num_classes) * num_anchors);
    d_cand = DeviceBuffer<Candidate>(cfg.max_candidates);
    d_count = DeviceBuffer<int>(1);
    h_cand = PinnedBuffer<Candidate>(cfg.max_candidates);
    h_count = PinnedBuffer<int>(1);
    host_cands.reserve(cfg.max_candidates);

    bindings.assign(2, nullptr);
    bindings[in_idx] = d_input.get();
    bindings[out_idx] = d_output.get();

    CP_CUDA_CHECK(cudaMemsetAsync(d_input.get(), 0, d_input.size() * sizeof(float), stream.get()));
    for (int i = 0; i < cfg.warmup_iterations; ++i) {
      if (!context->enqueueV2(bindings.data(), stream.get(), nullptr)) {
        throw std::runtime_error("TensorRT warm-up enqueue failed");
      }
    }
    stream.synchronize();
  }

  void detect(const GpuImageView& img, std::vector<Detection>& out) {
    const postprocess::Letterbox lb = postprocess::makeLetterbox(img.width, img.height, in_w, in_h);
    cudaStream_t s = stream.get();

    kernels::launchLetterbox(img, lb, d_input.get(), s);

    CP_CUDA_CHECK(cudaMemsetAsync(d_count.get(), 0, sizeof(int), s));
    if (!context->enqueueV2(bindings.data(), s, nullptr)) {
      throw std::runtime_error("TensorRT enqueueV2 failed");
    }

    kernels::launchDecode(d_output.get(), num_anchors, num_classes, cfg.conf_threshold,
                          d_cand.get(), d_count.get(), cfg.max_candidates, s);

    CP_CUDA_CHECK(cudaMemcpyAsync(h_count.get(), d_count.get(), sizeof(int),
                                  cudaMemcpyDeviceToHost, s));
    CP_CUDA_CHECK(cudaMemcpyAsync(h_cand.get(), d_cand.get(),
                                  static_cast<std::size_t>(cfg.max_candidates) * sizeof(Candidate),
                                  cudaMemcpyDeviceToHost, s));
    stream.synchronize();

    const int n = std::min(*h_count.get(), cfg.max_candidates);
    host_cands.assign(h_cand.get(), h_cand.get() + n);
    postprocess::nmsAndRescale(host_cands, lb, cfg.iou_threshold, cfg.max_detections, out);
  }

  TrtDetectorConfig cfg;
  TrtLogger logger;
  std::unique_ptr<nvinfer1::IRuntime> runtime;
  std::unique_ptr<nvinfer1::ICudaEngine> engine;
  std::unique_ptr<nvinfer1::IExecutionContext> context;
  CudaStream stream;

  int in_idx{-1}, out_idx{-1};
  int in_h{0}, in_w{0}, num_classes{0}, num_anchors{0};

  DeviceBuffer<float> d_input, d_output;
  DeviceBuffer<Candidate> d_cand;
  DeviceBuffer<int> d_count;
  PinnedBuffer<Candidate> h_cand;
  PinnedBuffer<int> h_count;
  std::vector<void*> bindings;
  std::vector<Candidate> host_cands;
};

TrtDetector::TrtDetector(const TrtDetectorConfig& cfg) : impl_(std::make_unique<Impl>(cfg)) {}
TrtDetector::~TrtDetector() = default;

void TrtDetector::detect(const GpuImageView& image, std::vector<Detection>& out) {
  impl_->detect(image, out);
}
int TrtDetector::inputWidth() const { return impl_->in_w; }
int TrtDetector::inputHeight() const { return impl_->in_h; }
int TrtDetector::numClasses() const { return impl_->num_classes; }

}
