#include <cstdint>

#include "cone_perception/cuda_utils.hpp"
#include "cone_perception/inference/cuda_kernels.hpp"

namespace cone_perception::kernels {
namespace {

__device__ __forceinline__ float4 loadBgra(const std::uint8_t* base, std::size_t pitch, int x,
                                           int y) {
  const uchar4 p = *reinterpret_cast<const uchar4*>(base + static_cast<std::size_t>(y) * pitch +
                                                    static_cast<std::size_t>(x) * 4);
  return make_float4(p.x, p.y, p.z, p.w);
}

__global__ void letterboxKernel(const std::uint8_t* __restrict__ src, std::size_t pitch,
                                int src_w, int src_h, float* __restrict__ dst, int dst_w,
                                int dst_h, int new_w, int new_h, int pad_left, int pad_top) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= dst_w || y >= dst_h) return;

  float r = 114.f / 255.f, g = r, b = r;
  const int ux = x - pad_left, uy = y - pad_top;
  if (ux >= 0 && ux < new_w && uy >= 0 && uy < new_h) {
    const float sx = (ux + 0.5f) * (static_cast<float>(src_w) / new_w) - 0.5f;
    const float sy = (uy + 0.5f) * (static_cast<float>(src_h) / new_h) - 0.5f;
    const float fx = sx - floorf(sx), fy = sy - floorf(sy);
    int x0 = static_cast<int>(floorf(sx)), y0 = static_cast<int>(floorf(sy));
    int x1 = min(x0 + 1, src_w - 1), y1 = min(y0 + 1, src_h - 1);
    x0 = max(x0, 0);
    y0 = max(y0, 0);
    const float4 p00 = loadBgra(src, pitch, x0, y0), p10 = loadBgra(src, pitch, x1, y0);
    const float4 p01 = loadBgra(src, pitch, x0, y1), p11 = loadBgra(src, pitch, x1, y1);
    const float w00 = (1.f - fx) * (1.f - fy), w10 = fx * (1.f - fy);
    const float w01 = (1.f - fx) * fy, w11 = fx * fy;
    constexpr float k = 1.f / 255.f;
    b = (p00.x * w00 + p10.x * w10 + p01.x * w01 + p11.x * w11) * k;
    g = (p00.y * w00 + p10.y * w10 + p01.y * w01 + p11.y * w11) * k;
    r = (p00.z * w00 + p10.z * w10 + p01.z * w01 + p11.z * w11) * k;
  }
  const int plane = dst_w * dst_h;
  const int idx = y * dst_w + x;
  dst[idx] = r;
  dst[plane + idx] = g;
  dst[2 * plane + idx] = b;
}

__global__ void decodeKernel(const float* __restrict__ out, int num_anchors, int num_classes,
                             float conf_thr, postprocess::Candidate* cand, int* count,
                             int max_cand) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num_anchors) return;

  float best = -1.f;
  int cls = -1;
  for (int c = 0; c < num_classes; ++c) {
    const float s = out[static_cast<std::size_t>(4 + c) * num_anchors + i];
    if (s > best) {
      best = s;
      cls = c;
    }
  }
  if (best < conf_thr) return;

  const float cx = out[i];
  const float cy = out[static_cast<std::size_t>(num_anchors) + i];
  const float w = out[static_cast<std::size_t>(2) * num_anchors + i];
  const float h = out[static_cast<std::size_t>(3) * num_anchors + i];

  const int slot = atomicAdd(count, 1);
  if (slot >= max_cand) return;
  cand[slot] = postprocess::Candidate{cx - 0.5f * w, cy - 0.5f * h, cx + 0.5f * w,
                                      cy + 0.5f * h, best, cls};
}

}

void launchLetterbox(const GpuImageView& src, const postprocess::Letterbox& lb, float* d_dst,
                     cudaStream_t stream) {
  const dim3 block(32, 8);
  const dim3 grid((lb.dst_w + block.x - 1) / block.x, (lb.dst_h + block.y - 1) / block.y);
  letterboxKernel<<<grid, block, 0, stream>>>(src.data, src.pitch_bytes, src.width, src.height,
                                              d_dst, lb.dst_w, lb.dst_h, lb.new_w, lb.new_h,
                                              lb.pad_left, lb.pad_top);
  CP_CUDA_CHECK(cudaGetLastError());
}

void launchDecode(const float* d_out, int num_anchors, int num_classes, float conf_thr,
                  postprocess::Candidate* d_cand, int* d_count, int max_cand,
                  cudaStream_t stream) {
  const int block = 256;
  const int grid = (num_anchors + block - 1) / block;
  decodeKernel<<<grid, block, 0, stream>>>(d_out, num_anchors, num_classes, conf_thr, d_cand,
                                           d_count, max_cand);
  CP_CUDA_CHECK(cudaGetLastError());
}

}
