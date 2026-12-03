// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (c) The DeePMD-kit developers.
// Modifications copyright (c) 2026 Xiaoyun Yu and ERStream contributors.
#include <torch/torch.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include "dpa4c_graph_compress_kernel.cuh"
namespace {
using namespace ERSTREAM_DPA_IMPL_NAMESPACE;
__global__ void replay(Arguments args) {
  constexpr int Channels = 32, Lmax = 2;
  constexpr bool HasSpin = false;
  using P = Profile<Channels, Lmax, HasSpin>;
  const long node = blockIdx.x;
  const int thread = threadIdx.x;
  const int center_type = args.atype[node + args.node_begin];
  __shared__ float moments[P::MomentWidth];
  for (int i = thread; i < P::MomentWidth; i += P::Threads)
    moments[i] = args.state[node * P::StateWidth + i];
  // These calibrated features were emitted before the saved moment write.
  // Preserve them explicitly rather than invert the rounded rsqrtf state.
  if (thread < 2)
    args.descriptor[node * P::OutputWidth + P::OutputDivisor + thread] =
        args.descriptor_gradient[node * 2 + thread];
  __syncthreads();
  readout_state<Channels, Lmax, HasSpin>(args, node, thread, center_type, moments);
}

torch::Tensor readout(torch::Tensor state, torch::Tensor atype,
    torch::Tensor embedding, torch::Tensor matrices, torch::Tensor mean,
    torch::Tensor inv_std, torch::Tensor divisors, int64_t begin, int64_t count) {
  using P = Profile<32, 2, false>;
  for (const auto& x : {state, embedding, matrices, mean, inv_std, divisors})
    TORCH_CHECK(x.is_cuda() && x.device() == state.device() &&
      x.is_contiguous() && x.scalar_type() == torch::kFloat32,
      "state readout requires contiguous same-device FP32 inputs");
  TORCH_CHECK(state.dim() == 2 && state.size(1) == P::StateWidth,
      "invalid moment state layout");
  TORCH_CHECK(divisors.sizes() == torch::IntArrayRef({state.size(0), 2}),
      "invalid calibrated divisor features");
  TORCH_CHECK(atype.is_cuda() && atype.device() == state.device() &&
      atype.is_contiguous() && atype.scalar_type() == torch::kInt64 &&
      atype.dim() == 1 && atype.numel() == state.size(0), "invalid atom types");
  TORCH_CHECK(begin >= 0 && count >= 0 && count <= ERSTREAM_DPA_NODE_TILE_LIMIT &&
      begin <= state.size(0) &&
      count <= state.size(0) - begin, "tile outside saved state");
  TORCH_CHECK(embedding.dim() == 2 && embedding.size(1) == 32 &&
      embedding.size(0) > 1 &&
      matrices.sizes() == torch::IntArrayRef({8, P::C1, P::C1}) &&
      mean.numel() == P::OutputWidth && inv_std.numel() == P::OutputWidth,
      "invalid readout constants");
  // Atom type values have already been validated by the descriptor producer.
  // This inference-only entry point requires that same validated type tensor.
  c10::cuda::CUDAGuard guard(state.device());
  auto output = torch::empty({count, P::OutputWidth}, state.options());
  if (!count) return output;
  Arguments args;
  args.node_begin = begin;
  args.state = state.data_ptr<float>() + begin * P::StateWidth;
  args.atype = atype.data_ptr<long>();
  args.type_embedding = embedding.data_ptr<float>();
  args.readout_matrices = matrices.data_ptr<float>();
  args.output_mean = mean.data_ptr<float>();
  args.output_inv_std = inv_std.data_ptr<float>();
  args.descriptor = output.data_ptr<float>();
  args.descriptor_gradient = divisors.data_ptr<float>() + begin * 2;
  replay<<<count, P::Threads, 0, at::cuda::getCurrentCUDAStream()>>>(args);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "state readout launch failed");
  return output;
}
}
TORCH_LIBRARY_FRAGMENT(ERSTREAM_DPA_NAMESPACE, library) {
  library.def("readout(Tensor state, Tensor atype, Tensor embedding, "
      "Tensor matrices, Tensor mean, Tensor inv_std, Tensor divisors, int begin, int count) -> Tensor",
      &readout);
}

// Host ABI reports the value compiled into this library, independently of receipts.
extern "C" int64_t erstream_dpa_node_tile_limit() {
  return ERSTREAM_DPA_NODE_TILE_LIMIT;
}
extern "C" const char* erstream_dpa_registration_namespace() {
  return ERSTREAM_DPA_STRING(ERSTREAM_DPA_NAMESPACE);
}
