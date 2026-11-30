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
  // === Step 4. Align and project the wide degrees ===
  __shared__ float aligned[P::AlignedWidth];
  if (thread < P::C1) {
#pragma unroll
    for (int component = 0; component < 3; ++component) {
      float value = 0.0f;
      for (int input = 0; input < P::C1; ++input) {
        value = fmaf(moments[P::VectorOffset + component * P::C1 + input],
                     readout_weight<Channels, Lmax>(args.readout_matrices, 0,
                                                    input, thread),
                     value);
      }
      aligned[component * P::C1 + thread] = value;
    }
  }
  if (thread < P::C2) {
#pragma unroll
    for (int component = 0; component < 5; ++component) {
      float value = 0.0f;
      for (int input = 0; input < P::C2; ++input) {
        value = fmaf(moments[P::TensorOffset + component * P::C2 + input],
                     readout_weight<Channels, Lmax>(args.readout_matrices, 2,
                                                    input, thread),
                     value);
      }
      aligned[3 * P::C1 + component * P::C2 + thread] = value;
    }
  }
  __syncthreads();

  __shared__ float probes[P::ProbeWidth];
  if (thread < P::K1) {
#pragma unroll
    for (int component = 0; component < 3; ++component) {
      float value = 0.0f;
      for (int input = 0; input < P::C1; ++input) {
        value = fmaf(aligned[component * P::C1 + input],
                     readout_weight<Channels, Lmax>(args.readout_matrices, 4,
                                                    input, thread),
                     value);
      }
      probes[component * P::K1 + thread] = value;
    }
  }
  if (thread < P::K2) {
#pragma unroll
    for (int component = 0; component < 5; ++component) {
      float value = 0.0f;
      for (int input = 0; input < P::C2; ++input) {
        value = fmaf(aligned[3 * P::C1 + component * P::C2 + input],
                     readout_weight<Channels, Lmax>(args.readout_matrices, 6,
                                                    input, thread),
                     value);
      }
      probes[3 * P::K1 + component * P::K2 + thread] = value;
    }
  }
  __syncthreads();

  // === Step 5. Emit the invariant blocks ===
  for (int channel = thread; channel < Channels; channel += P::Threads) {
    store_descriptor(args.descriptor, args.output_mean, args.output_inv_std,
                     node, P::OutputWidth, P::OutputScalar + channel,
                     moments[P::ScalarOffset + channel]);
    store_descriptor(
        args.descriptor, args.output_mean, args.output_inv_std, node,
        P::OutputWidth, P::OutputType + channel,
        __ldg(args.type_embedding + static_cast<long>(center_type) * Channels +
              channel));
  }

  for (int pair = thread; pair < P::Gram1; pair += P::Threads) {
    int row, column;
    decode_upper_pair(pair, P::C1, row, column);
    float value = 0.0f;
#pragma unroll
    for (int component = 0; component < 3; ++component) {
      value = fmaf(aligned[component * P::C1 + row],
                   aligned[component * P::C1 + column], value);
    }
    store_descriptor(args.descriptor, args.output_mean, args.output_inv_std,
                     node, P::OutputWidth, P::OutputGram1 + pair,
                     (row == column ? 1.0f : kSqrtTwo) * value);
  }
  for (int pair = thread; pair < P::Gram2; pair += P::Threads) {
    int row, column;
    decode_upper_pair(pair, P::C2, row, column);
    float value = 0.0f;
#pragma unroll
    for (int component = 0; component < 5; ++component) {
      value = fmaf(aligned[3 * P::C1 + component * P::C2 + row],
                   aligned[3 * P::C1 + component * P::C2 + column], value);
    }
    store_descriptor(args.descriptor, args.output_mean, args.output_inv_std,
                     node, P::OutputWidth, P::OutputGram2 + pair,
                     (row == column ? 1.0f : kSqrtTwo) * value);
  }
  if constexpr (Lmax >= 3) {
    if (thread < Lmax - 2) {
      const int offset = P::HighOffset + (thread == 0 ? 0 : P::High3);
      const int count = 2 * (3 + thread) + 1;
      float value = 0.0f;
      for (int component = 0; component < count; ++component) {
        const float moment = moments[offset + component];
        value = fmaf(moment, moment, value);
      }
      store_descriptor(args.descriptor, args.output_mean, args.output_inv_std,
                       node, P::OutputWidth, P::OutputGram3 + thread, value);
    }
  }

  for (int output = thread; output < P::Bis112; output += P::Threads) {
    const int tensor_index = output % P::K2;
    int first, second;
    decode_upper_pair(output / P::K2, P::K1, first, second);
    float packed[5];
    float left[3];
    float right[3];
#pragma unroll
    for (int component = 0; component < 5; ++component) {
      packed[component] = probes[3 * P::K1 + component * P::K2 + tensor_index];
    }
#pragma unroll
    for (int component = 0; component < 3; ++component) {
      left[component] = probes[component * P::K1 + first];
      right[component] = probes[component * P::K1 + second];
    }
    float product[3];
    matrix_vector(packed_to_stf(packed), right, product);
    const float value =
        -kInvSqrtFive *
        (left[0] * product[0] + left[1] * product[1] + left[2] * product[2]);
    store_descriptor(args.descriptor, args.output_mean, args.output_inv_std,
                     node, P::OutputWidth, P::OutputBis112 + output,
                     (first == second ? 1.0f : kSqrtTwo) * value);
  }

  if (thread < P::Bis222) {
    constexpr int entries[4][3] = {{0, 0, 0}, {0, 0, 1}, {0, 1, 1}, {1, 1, 1}};
    constexpr float scales[4] = {1.0f, kSqrtThree, kSqrtThree, 1.0f};
    Matrix3 matrices[3];
#pragma unroll
    for (int axis = 0; axis < 3; ++axis) {
      float packed[5];
#pragma unroll
      for (int component = 0; component < 5; ++component) {
        packed[component] =
            probes[3 * P::K1 + component * P::K2 + entries[thread][axis]];
      }
      matrices[axis] = packed_to_stf(packed);
    }
    const float value =
        kBis222Scale *
        matrix_trace(matrix_product(matrix_product(matrices[0], matrices[1]),
                                    matrices[2]));
    store_descriptor(args.descriptor, args.output_mean, args.output_inv_std,
                     node, P::OutputWidth, P::OutputBis222 + thread,
                     scales[thread] * value);
  }

  if constexpr (Lmax >= 3) {
    for (int record = 0; record < args.coupling_count; ++record) {
      const int* meta = args.coupling_meta + record * 8;
      const int degree_1 = meta[0];
      const int degree_2 = meta[1];
      const int degree_3 = meta[2];
      const int nonzero_begin = meta[3];
      const int nonzero_count = meta[4];
      const int probe_begin = meta[5];
      const int probe_count = meta[6];
      const int coordinate = meta[7];
      for (int output = thread; output < probe_count; output += P::Threads) {
        const int selection = __ldg(args.coupling_entry + probe_begin + output);
        const int index_1 = selection & 0xFF;
        const int index_2 = (selection >> 8) & 0xFF;
        const int index_3 = (selection >> 16) & 0xFF;
        float value = 0.0f;
        for (int term = 0; term < nonzero_count; ++term) {
          const int components =
              __ldg(args.coupling_entry + nonzero_begin + term);
          const float weight =
              __ldg(args.coupling_value + nonzero_begin + term);
          const float first = probe_value<Channels, Lmax>(
              probes, moments, degree_1, components & 0xFF, index_1);
          const float second = probe_value<Channels, Lmax>(
              probes, moments, degree_2, (components >> 8) & 0xFF, index_2);
          const float third = probe_value<Channels, Lmax>(
              probes, moments, degree_3, (components >> 16) & 0xFF, index_3);
          value = fmaf(weight * first * second, third, value);
        }
        store_descriptor(
            args.descriptor, args.output_mean, args.output_inv_std, node,
            P::OutputWidth, coordinate + output,
            value * __ldg(args.coupling_value + probe_begin + output));
      }
    }
  }

  for (int output = thread; output < P::Quartic; output += P::Threads) {
    const int vector_index = output % P::K1;
    const int tensor_index = output / P::K1;
    float packed[5];
    float value[3];
#pragma unroll
    for (int component = 0; component < 5; ++component) {
      packed[component] = probes[3 * P::K1 + component * P::K2 + tensor_index];
    }
#pragma unroll
    for (int component = 0; component < 3; ++component) {
      value[component] = probes[component * P::K1 + vector_index];
    }
    float product[3];
    matrix_vector(packed_to_stf(packed), value, product);
    store_descriptor(args.descriptor, args.output_mean, args.output_inv_std,
                     node, P::OutputWidth, P::OutputQuartic + output,
                     product[0] * product[0] + product[1] * product[1] +
                         product[2] * product[2]);
  }

  // === Step 6. Emit the spin invariants of even spin order ===
  if constexpr (HasSpin) {
    for (int pair = thread; pair < P::SpinGramVector; pair += P::Threads) {
      int row, column;
      decode_upper_pair(pair, P::SpinVectorWidth, row, column);
      float value = 0.0f;
#pragma unroll
      for (int component = 0; component < 3; ++component) {
        value =
            fmaf(spin_vector_value<Channels, Lmax>(moments, component, row),
                 spin_vector_value<Channels, Lmax>(moments, component, column),
                 value);
      }
      store_descriptor(args.descriptor, args.output_mean, args.output_inv_std,
                       node, P::OutputWidth, P::OutputSpinGramVector + pair,
                       (row == column ? 1.0f : kSqrtTwo) * value);
    }
    if (thread < P::SpinGramTensor) {
      int row, column;
      decode_spin_tensor_pair(thread, row, column);
      float value = 0.0f;
#pragma unroll
      for (int component = 0; component < 5; ++component) {
        value =
            fmaf(spin_tensor_value<Channels, Lmax>(moments, component, row),
                 spin_tensor_value<Channels, Lmax>(moments, component, column),
                 value);
      }
      store_descriptor(args.descriptor, args.output_mean, args.output_inv_std,
                       node, P::OutputWidth, P::OutputSpinGramTensor + thread,
                       (row == column ? 1.0f : kSqrtTwo) * value);
    }
    // Cross Gram against the unaligned geometric degree-two moments. Both
    // factors have even spin order, and with a unit direction the on-site row
    // evaluates to the single-ion anisotropy sum over neighbours.
    for (int output = thread; output < P::SpinCross; output += P::Threads) {
      const int probe = output / P::C2;
      const int channel = output % P::C2;
      float value = 0.0f;
#pragma unroll
      for (int component = 0; component < 5; ++component) {
        value =
            fmaf(spin_tensor_value<Channels, Lmax>(moments, component, probe),
                 moments[P::TensorOffset + component * P::C2 + channel], value);
      }
      store_descriptor(args.descriptor, args.output_mean, args.output_inv_std,
                       node, P::OutputWidth, P::OutputSpinCross + output,
                       value);
    }
    for (int channel = thread; channel < P::Cs; channel += P::Threads) {
      store_descriptor(args.descriptor, args.output_mean, args.output_inv_std,
                       node, P::OutputWidth, P::OutputSpinMagnitude + channel,
                       moments[P::SpinMagnitude + channel]);
      store_descriptor(args.descriptor, args.output_mean, args.output_inv_std,
                       node, P::OutputWidth,
                       P::OutputSpinCoordination + channel,
                       moments[P::SpinCoordination + channel]);
    }
  }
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
  TORCH_CHECK(begin >= 0 && count >= 0 && begin <= state.size(0) &&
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
