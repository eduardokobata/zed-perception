#pragma once

#include <cuda_runtime.h>

#include "cone_perception/inference/postprocess.hpp"
#include "cone_perception/types.hpp"

namespace cone_perception::kernels {

void launchLetterbox(const GpuImageView& src, const postprocess::Letterbox& lb, float* d_dst,
                     cudaStream_t stream);

void launchDecode(const float* d_out, int num_anchors, int num_classes, float conf_thr,
                  postprocess::Candidate* d_cand, int* d_count, int max_cand, cudaStream_t stream);

}
