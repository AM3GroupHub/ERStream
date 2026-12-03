// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (c) The DeePMD-kit developers.
// Modifications copyright (c) 2026 Xiaoyun Yu and ERStream contributors.
//
// Torch bindings of the compressed degree-wise DPA4C descriptor.
//
// This translation unit owns argument validation, the scalar-width dispatch,
// and the operator registration. The kernels themselves are instantiated in
// one translation unit per scalar width.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <torch/torch.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <tuple>
#include <vector>

#include "dpa4c_graph_compress_launch.h"


namespace {

using ERSTREAM_DPA_IMPL_NAMESPACE::Arguments;
using ERSTREAM_DPA_IMPL_NAMESPACE::IndexKind;
using ERSTREAM_DPA_IMPL_NAMESPACE::Profile;
using ERSTREAM_DPA_IMPL_NAMESPACE::TableLayout;
using ERSTREAM_DPA_IMPL_NAMESPACE::kTableLayout;

#define DPA4C_CHECK_LAUNCH(name)                                              \
  do {                                                                        \
    const cudaError_t error = cudaGetLastError();                             \
    TORCH_CHECK(error == cudaSuccess, name, ": ", cudaGetErrorString(error)); \
  } while (0)

/// Every width the host must reproduce to validate one operator invocation.
struct Dimensions {
  int moment_width;
  int output_width;
  int degree_one;
  int coupling_records;
  int spin_channels;
};

template <int Channels, int Lmax, bool HasSpin>
Dimensions dimensions_of() {
  using P = Profile<Channels, Lmax, HasSpin>;
  return {P::MomentWidth, P::OutputWidth, P::C1,
          ERSTREAM_DPA_IMPL_NAMESPACE::coupling_record_count(Lmax), P::Cs};
}

template <int Channels, bool HasSpin>
Dimensions dimensions_for(int lmax) {
  switch (lmax) {
    case 2:
      return dimensions_of<Channels, 2, HasSpin>();
    case 3:
      return dimensions_of<Channels, 3, HasSpin>();
    case 4:
      return dimensions_of<Channels, 4, HasSpin>();
    default:
      TORCH_CHECK(false, "dpa4c_graph_compress: unsupported lmax ", lmax);
  }
}

Dimensions profile_dimensions(int channels, int lmax, bool has_spin) {
#define DPA4C_DIMENSIONS(width)                           \
  if (channels == width) {                                \
    return has_spin ? dimensions_for<width, true>(lmax)   \
                    : dimensions_for<width, false>(lmax); \
  }
  DPA4C_FOR_EACH_CHANNEL(DPA4C_DIMENSIONS)
#undef DPA4C_DIMENSIONS
  TORCH_CHECK(false, "dpa4c_graph_compress: unsupported channels ", channels);
}

void dispatch(int channels,
              bool backward,
              const Arguments& arguments,
              cudaStream_t stream) {
#define DPA4C_DISPATCH(width)                                    \
  if (channels == width) {                                       \
    if (backward) {                                              \
      ERSTREAM_DPA_IMPL_NAMESPACE::launch_backward_c##width(arguments, stream); \
    } else {                                                     \
      ERSTREAM_DPA_IMPL_NAMESPACE::launch_forward_c##width(arguments, stream);  \
    }                                                            \
    DPA4C_CHECK_LAUNCH("dpa4c_graph_compress");                  \
    return;                                                      \
  }
  DPA4C_FOR_EACH_CHANNEL(DPA4C_DISPATCH)
#undef DPA4C_DISPATCH
  TORCH_CHECK(false, "dpa4c_graph_compress: unsupported channels ", channels);
}

/// Immutable tensors and scalars shared by both directions of the operator.
struct Payload {
  torch::Tensor edge_index;
  torch::Tensor edge_mask;
  torch::Tensor destination_order;
  torch::Tensor destination_row_ptr;
  torch::Tensor atype;
  torch::Tensor table;
  torch::Tensor pair_film;
  torch::Tensor pair_mixing;
  torch::Tensor type_embedding;
  torch::Tensor readout_matrices;
  torch::Tensor coupling_meta;
  torch::Tensor coupling_entry;
  torch::Tensor coupling_value;
  torch::Tensor output_mean;
  torch::Tensor output_inv_std;
  // Native spin inputs. Empty together when the descriptor is spin free.
  torch::Tensor spin;
  torch::Tensor spin_pair;
  torch::Tensor spin_type;
  bool canonical;
  int64_t lmax;
  double table_stride;
  double table_max;
  double rcut;
  double eps;
  double degree_floor;
  int64_t node_begin = 0;
};

IndexKind index_kind_of(const torch::Tensor& edge_index) {
  switch (edge_index.scalar_type()) {
    case torch::kInt32:
    case torch::kUInt32:
      return IndexKind::Bits32;
    case torch::kInt64:
      return IndexKind::Bits64;
    default:
      TORCH_CHECK(false,
                  "dpa4c_graph_compress: edge indices must be int32, uint32, "
                  "or int64");
  }
}

Arguments build_arguments(const Payload& payload,
                          const torch::Tensor& edge_vec,
                          int channels,
                          const Dimensions& widths) {
  // A tiled caller passes a slice of the destination row pointer, so the run
  // length follows the slice while the type table stays system-wide.
  const long node_count = payload.destination_row_ptr.numel() - 1;
  const int type_count = static_cast<int>(payload.type_embedding.size(0));
  const int radial_modes = payload.pair_mixing.numel() == 0
                               ? 0
                               : static_cast<int>(payload.pair_mixing.size(2));

  const torch::Device device = edge_vec.device();
  for (const torch::Tensor* tensor :
       {&edge_vec, &payload.edge_index, &payload.edge_mask,
        &payload.destination_order, &payload.destination_row_ptr,
        &payload.atype, &payload.table, &payload.pair_film,
        &payload.pair_mixing, &payload.type_embedding,
        &payload.readout_matrices, &payload.coupling_meta,
        &payload.coupling_entry, &payload.coupling_value, &payload.output_mean,
        &payload.output_inv_std}) {
    TORCH_CHECK(tensor->is_cuda() && tensor->device() == device,
                "dpa4c_graph_compress: every tensor input must be a CUDA "
                "tensor on the device of edge_vec");
    TORCH_CHECK(tensor->is_contiguous(),
                "dpa4c_graph_compress: all tensor inputs must be contiguous");
  }
  TORCH_CHECK(payload.destination_order.scalar_type() ==
                  payload.edge_index.scalar_type(),
              "dpa4c_graph_compress: destination_order dtype must match "
              "edge_index");
  TORCH_CHECK(payload.canonical ||
                  payload.destination_order.numel() == edge_vec.size(0),
              "dpa4c_graph_compress: non-canonical input requires one "
              "destination_order entry per edge");
  TORCH_CHECK(payload.edge_mask.scalar_type() == torch::kBool,
              "dpa4c_graph_compress: edge_mask must be bool");
  TORCH_CHECK(
      payload.destination_row_ptr.scalar_type() == torch::kInt64 &&
          payload.atype.scalar_type() == torch::kInt64,
      "dpa4c_graph_compress: row pointers and atom types must be int64");
  TORCH_CHECK(payload.coupling_meta.scalar_type() == torch::kInt32 &&
                  payload.coupling_entry.scalar_type() == torch::kInt32,
              "dpa4c_graph_compress: the coupling layout must be int32");
  for (const torch::Tensor* tensor :
       {&payload.table, &payload.pair_film, &payload.pair_mixing,
        &payload.type_embedding, &payload.readout_matrices,
        &payload.coupling_value, &payload.output_mean,
        &payload.output_inv_std}) {
    TORCH_CHECK(tensor->scalar_type() == torch::kFloat32,
                "dpa4c_graph_compress: tables and weights must be fp32");
  }
  TORCH_CHECK(payload.lmax >= 2 && payload.lmax <= 4,
              "dpa4c_graph_compress: lmax must be 2, 3, or 4");
  TORCH_CHECK(payload.table_max >= payload.rcut,
              "dpa4c_graph_compress: table_max must cover rcut");
  // The shared mode cache is sized from a compile-time maximum and the split
  // spline row assumes an even table width, so the rank set is closed.
  TORCH_CHECK(radial_modes == 0 || radial_modes == 2 || radial_modes == 4 ||
                  radial_modes == 8,
              "dpa4c_graph_compress: radial_modes must be 0, 2, 4, or 8, got ",
              radial_modes);
  TORCH_CHECK(edge_vec.dim() == 2 && edge_vec.size(1) == 3,
              "dpa4c_graph_compress: edge_vec must have shape (E, 3)");
  TORCH_CHECK(payload.table.dim() == 2 && payload.table.size(0) > 0 &&
                  payload.table.size(1) == 6 * (channels + radial_modes),
              "dpa4c_graph_compress: invalid radial table shape");
  TORCH_CHECK(payload.type_embedding.dim() == 2 && type_count > 1,
              "dpa4c_graph_compress: invalid type embedding shape");
  TORCH_CHECK(
      payload.pair_film.sizes() ==
          torch::IntArrayRef(
              {static_cast<long>(type_count) * type_count, channels, 2}),
      "dpa4c_graph_compress: invalid PairFiLM cache shape");
  TORCH_CHECK(
      radial_modes == 0 ||
          payload.pair_mixing.sizes() ==
              torch::IntArrayRef({static_cast<long>(type_count) * type_count,
                                  channels, radial_modes}),
      "dpa4c_graph_compress: invalid mode-mixing cache shape");
  // The kernel addresses the packed projections with a fixed degree-one
  // stride, so the padded block must have exactly that extent.
  TORCH_CHECK(payload.readout_matrices.sizes() ==
                  torch::IntArrayRef({8, widths.degree_one, widths.degree_one}),
              "dpa4c_graph_compress: invalid readout matrix shape");
  TORCH_CHECK(payload.coupling_meta.dim() == 2 &&
                  payload.coupling_meta.size(1) == 8 &&
                  payload.coupling_meta.size(0) == widths.coupling_records,
              "dpa4c_graph_compress: the coupling layout must describe ",
              widths.coupling_records, " degree triples");
  TORCH_CHECK(payload.coupling_entry.numel() == payload.coupling_value.numel(),
              "dpa4c_graph_compress: coupling coordinates and values must "
              "have equal length");
  TORCH_CHECK(payload.output_mean.numel() == widths.output_width &&
                  payload.output_inv_std.numel() == widths.output_width,
              "dpa4c_graph_compress: invalid output calibration shape");
  // A run covers ``node_count`` destination rows starting at ``node_begin``;
  // the type table is system-wide because neighbor lookups index it with
  // absolute source indices. Whole-system entry points additionally require
  // the two to describe the same node axis.
  TORCH_CHECK(payload.atype.size(0) >= payload.node_begin + node_count,
              "dpa4c_graph_compress: atype does not cover the destination "
              "node window");

  // === Native spin ===
  // The three inputs are present together or not at all. ``spin`` spans the
  // absolute node axis because neighbour lookups address it with source
  // indices, and ``spin_type`` packs the four per-type scalars a node reads.
  const bool has_spin = payload.spin.dim() == 2;
  if (has_spin) {
    for (const torch::Tensor* tensor :
         {&payload.spin, &payload.spin_pair, &payload.spin_type}) {
      TORCH_CHECK(tensor->is_cuda() && tensor->device() == device &&
                      tensor->is_contiguous() &&
                      tensor->scalar_type() == torch::kFloat32,
                  "dpa4c_graph_compress: spin inputs must be contiguous fp32 "
                  "CUDA tensors on the device of edge_vec");
    }
    TORCH_CHECK(payload.spin.dim() == 2 && payload.spin.size(1) == 3 &&
                    payload.spin.size(0) == payload.atype.size(0),
                "dpa4c_graph_compress: spin must have shape (N_all, 3)");
    TORCH_CHECK(
        payload.spin_pair.sizes() ==
            torch::IntArrayRef({static_cast<long>(type_count) * type_count,
                                widths.spin_channels, 2}),
        "dpa4c_graph_compress: invalid ordered spin cache shape");
    TORCH_CHECK(payload.spin_type.sizes() ==
                    torch::IntArrayRef({static_cast<long>(type_count), 4}),
                "dpa4c_graph_compress: invalid per-type spin table shape");
  } else {
    TORCH_CHECK(
        payload.spin.dim() == 1 && payload.spin.numel() == 0 &&
            payload.spin_pair.numel() == 0 && payload.spin_type.numel() == 0,
        "dpa4c_graph_compress: absent spin must be a rank-one empty tensor, "
        "and spin tables require a spin input");
  }

  Arguments arguments;
  arguments.has_spin = has_spin;
  arguments.spin = has_spin ? payload.spin.data_ptr<float>() : nullptr;
  arguments.spin_pair =
      has_spin ? payload.spin_pair.data_ptr<float>() : nullptr;
  arguments.spin_type =
      has_spin ? payload.spin_type.data_ptr<float>() : nullptr;
  arguments.node_count = node_count;
  arguments.edge_count = edge_vec.size(0);
  arguments.lmax = static_cast<int>(payload.lmax);
  if constexpr (kTableLayout == TableLayout::FoldedTypePair) {
    TORCH_CHECK(radial_modes == 0 && payload.table.size(0) % (type_count*type_count) == 0,
        "pair-table ABI requires composed coefficients and no runtime modes");
    arguments.interval_count = static_cast<int>(payload.table.size(0)/(type_count*type_count));
  } else {
    arguments.interval_count = static_cast<int>(payload.table.size(0));
  }
  arguments.type_count = type_count;
  arguments.table_width = channels + radial_modes;
  arguments.radial_modes = radial_modes;
  arguments.coupling_count = static_cast<int>(payload.coupling_meta.size(0));
  arguments.table_stride = static_cast<float>(payload.table_stride);
  arguments.table_max = static_cast<float>(payload.table_max);
  arguments.rcut = static_cast<float>(payload.rcut);
  arguments.eps = static_cast<float>(payload.eps);
  arguments.degree_floor = static_cast<float>(payload.degree_floor);
  arguments.canonical = payload.canonical;
  arguments.index_kind = index_kind_of(payload.edge_index);
  arguments.edge_index = payload.edge_index.data_ptr();
  arguments.destination_order = payload.destination_order.numel() != 0
                                    ? payload.destination_order.data_ptr()
                                    : nullptr;
  arguments.edge_vec = edge_vec.data_ptr<float>();
  arguments.edge_mask = payload.edge_mask.numel() != 0
                            ? payload.edge_mask.data_ptr<bool>()
                            : nullptr;
  arguments.destination_row_ptr = payload.destination_row_ptr.data_ptr<long>();
  arguments.node_begin = payload.node_begin;
  arguments.atype = payload.atype.data_ptr<long>();
  arguments.table = payload.table.data_ptr<float>();
  arguments.pair_film = payload.pair_film.data_ptr<float>();
  arguments.pair_mixing =
      radial_modes != 0 ? payload.pair_mixing.data_ptr<float>() : nullptr;
  arguments.type_embedding = payload.type_embedding.data_ptr<float>();
  arguments.readout_matrices = payload.readout_matrices.data_ptr<float>();
  arguments.coupling_meta = payload.coupling_meta.data_ptr<int>();
  arguments.coupling_entry = payload.coupling_entry.data_ptr<int>();
  arguments.coupling_value = payload.coupling_value.data_ptr<float>();
  arguments.output_mean = payload.output_mean.data_ptr<float>();
  arguments.output_inv_std = payload.output_inv_std.data_ptr<float>();
  return arguments;
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> dpa4c_graph_compress(
    torch::Tensor edge_vec,
    torch::Tensor edge_index,
    torch::Tensor edge_mask,
    torch::Tensor destination_order,
    torch::Tensor destination_row_ptr,
    torch::Tensor atype,
    torch::Tensor table,
    torch::Tensor pair_film,
    torch::Tensor pair_mixing,
    torch::Tensor type_embedding,
    torch::Tensor readout_matrices,
    torch::Tensor coupling_meta,
    torch::Tensor coupling_entry,
    torch::Tensor coupling_value,
    torch::Tensor output_mean,
    torch::Tensor output_inv_std,
    torch::Tensor spin,
    torch::Tensor spin_pair,
    torch::Tensor spin_type,
    bool canonical,
    int64_t lmax,
    double table_stride,
    double table_max,
    double rcut,
    double eps,
    double degree_floor) {
  const Payload payload{edge_index,
                        edge_mask,
                        destination_order,
                        destination_row_ptr,
                        atype,
                        table,
                        pair_film,
                        pair_mixing,
                        type_embedding,
                        readout_matrices,
                        coupling_meta,
                        coupling_entry,
                        coupling_value,
                        output_mean,
                        output_inv_std,
                        spin,
                        spin_pair,
                        spin_type,
                        canonical,
                        lmax,
                        table_stride,
                        table_max,
                        rcut,
                        eps,
                        degree_floor};
  const long node_count = destination_row_ptr.numel() - 1;
  // The destination row pointer defines the node axis; the type table must
  // describe exactly that axis, or the two disagree on how many nodes exist.
  TORCH_CHECK(atype.size(0) == destination_row_ptr.numel() - 1,
              "dpa4c_graph_compress: atype and destination_row_ptr describe "
              "different node counts");
  const int channels = static_cast<int>(type_embedding.size(1));
  const Dimensions widths =
      profile_dimensions(channels, static_cast<int>(lmax), spin.dim() == 2);
  TORCH_CHECK(edge_vec.is_cuda(),
              "dpa4c_graph_compress: edge_vec must be a CUDA tensor");
  const c10::cuda::CUDAGuard device_guard(edge_vec.device());
  auto options = edge_vec.options().dtype(torch::kFloat32);
  auto descriptor = torch::empty({node_count, widths.output_width}, options);
  auto state = torch::empty({node_count, 0}, options);
  if (node_count == 0) {
    return {descriptor, state};
  }
  auto edge_vec_float = edge_vec.to(torch::kFloat32).contiguous();
  Arguments arguments =
      build_arguments(payload, edge_vec_float, channels, widths);
  arguments.descriptor = descriptor.data_ptr<float>();
  arguments.state_out = nullptr;
  dispatch(channels, false, arguments, at::cuda::getCurrentCUDAStream());
  return {descriptor, state};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
dpa4c_graph_compress_backward_impl(torch::Tensor descriptor_gradient,
                                   torch::Tensor descriptor_gradient2,
                                   torch::Tensor charge_weights, torch::Tensor energy_seed,
                                   torch::Tensor state,
                                   torch::Tensor edge_vec,
                                   torch::Tensor edge_index,
                                   torch::Tensor edge_mask,
                                   torch::Tensor destination_order,
                                   torch::Tensor destination_row_ptr,
                                   torch::Tensor atype,
                                   torch::Tensor table,
                                   torch::Tensor pair_film,
                                   torch::Tensor pair_mixing,
                                   torch::Tensor type_embedding,
                                   torch::Tensor readout_matrices,
                                   torch::Tensor coupling_meta,
                                   torch::Tensor coupling_entry,
                                   torch::Tensor coupling_value,
                                   torch::Tensor output_mean,
                                   torch::Tensor output_inv_std,
                                   torch::Tensor spin,
                                   torch::Tensor spin_pair,
                                   torch::Tensor spin_type,
                                   bool canonical,
                                   int64_t lmax,
                                   double table_stride,
                                   double table_max,
                                   double rcut,
                                   double eps,
                                   double degree_floor,
                                   bool reuse_state) {
  const Payload payload{edge_index,
                        edge_mask,
                        destination_order,
                        destination_row_ptr,
                        atype,
                        table,
                        pair_film,
                        pair_mixing,
                        type_embedding,
                        readout_matrices,
                        coupling_meta,
                        coupling_entry,
                        coupling_value,
                        output_mean,
                        output_inv_std,
                        spin,
                        spin_pair,
                        spin_type,
                        canonical,
                        lmax,
                        table_stride,
                        table_max,
                        rcut,
                        eps,
                        degree_floor};
  const bool has_spin = spin.dim() == 2;
  const long node_count = destination_row_ptr.numel() - 1;
  // The destination row pointer defines the node axis; the type table must
  // describe exactly that axis, or the two disagree on how many nodes exist.
  TORCH_CHECK(
      atype.size(0) == destination_row_ptr.numel() - 1,
      "dpa4c_graph_compress_backward: atype and destination_row_ptr describe "
      "different node counts");
  const int channels = static_cast<int>(type_embedding.size(1));
  const Dimensions widths =
      profile_dimensions(channels, static_cast<int>(lmax), has_spin);
  TORCH_CHECK(edge_vec.is_cuda(),
              "dpa4c_graph_compress_backward: edge_vec must be a CUDA tensor");
  const c10::cuda::CUDAGuard device_guard(edge_vec.device());
  TORCH_CHECK(state.is_cuda() && state.device() == edge_vec.device() &&
                  state.is_contiguous() &&
                  state.scalar_type() == torch::kFloat32 &&
                  state.sizes() ==
                      torch::IntArrayRef({node_count, widths.moment_width + 2}),
              "dpa4c_graph_compress_backward: invalid saved state");
  TORCH_CHECK(
      descriptor_gradient.is_cuda() &&
          descriptor_gradient.device() == edge_vec.device() &&
          descriptor_gradient.numel() == node_count * widths.output_width,
      "dpa4c_graph_compress_backward: invalid descriptor gradient");
  for (const auto* gradient : {&descriptor_gradient, &descriptor_gradient2}) {
    TORCH_CHECK(gradient->is_cuda() && gradient->device() == edge_vec.device()
        && gradient->scalar_type() == torch::kFloat32 && gradient->is_contiguous()
        && gradient->sizes() == torch::IntArrayRef({node_count, widths.output_width}),
        "split cotangents require contiguous FP32 [nodes, descriptor_width]");
  }
  TORCH_CHECK(charge_weights.is_cuda() && charge_weights.device() == edge_vec.device()
      && charge_weights.scalar_type() == torch::kFloat64 && charge_weights.is_contiguous()
      && charge_weights.numel() == node_count, "invalid charge weights");
  TORCH_CHECK(energy_seed.is_cuda() && energy_seed.device() == edge_vec.device()
      && energy_seed.scalar_type() == torch::kFloat32 && energy_seed.is_contiguous()
      && energy_seed.numel() == node_count, "invalid energy seed");
  auto float_options = edge_vec.options().dtype(torch::kFloat32);
  // Every absent output receives its own allocation. The schema declares three
  // unannotated results, so returning one empty tensor in two slots would
  // introduce an alias the schema does not describe, which is undefined under
  // functionalization for all three inputs rather than only for spin.
  const auto absent = [&float_options] {
    return torch::empty({0}, float_options);
  };
  if (node_count == 0) {
    if (has_spin) {
      return {torch::zeros_like(edge_vec),
              torch::empty({node_count, 3}, float_options),
              torch::empty(edge_vec.sizes(), float_options)};
    }
    return {torch::zeros_like(edge_vec), absent(), absent()};
  }
  auto descriptor_gradient_float =
      descriptor_gradient.to(torch::kFloat32).contiguous();
  auto edge_vec_float = edge_vec.to(torch::kFloat32).contiguous();
  TORCH_CHECK(channels == 32 && lmax == 2 && !has_spin && !reuse_state, "dual backward requires C32 L2 no spin and retained state");
  auto edge_gradient = torch::zeros({node_count, 3}, float_options.dtype(torch::kFloat64));
  // The moment cotangent has exactly the layout of the saved state, so an
  // inference caller that no longer needs the state can reuse its storage.
  const long run = std::min(node_count, 32768L);
  auto moment_gradient = torch::empty({2 * run, widths.moment_width + 2}, float_options);
  // The on-site magnetic gradient closes in the node kernel; the neighbour
  // part is emitted per edge and reduced onto source nodes by the shared edge
  // assembly, which already walks the source CSR for the conservative force.
  auto spin_gradient =
      torch::zeros({node_count, 3, 3}, float_options.dtype(torch::kFloat64));
  auto edge_spin_gradient =
      torch::empty({node_count, 9}, float_options.dtype(torch::kFloat64));
  auto weighted_gradient = torch::empty({run, widths.output_width}, float_options);
  Arguments arguments =
      build_arguments(payload, edge_vec_float, channels, widths);
  arguments.charge_weights = charge_weights.data_ptr<double>();
  arguments.energy_seed = energy_seed.data_ptr<float>();
  arguments.weighted_gradient = weighted_gradient.data_ptr<float>();
  arguments.descriptor_gradient = descriptor_gradient_float.data_ptr<float>();
  arguments.state = state.data_ptr<float>();
  arguments.moment_gradient = moment_gradient.data_ptr<float>();
  arguments.born_accum = spin_gradient.data_ptr<double>();
  arguments.force_accum = edge_gradient.data_ptr<double>();
  arguments.virial_partial = edge_spin_gradient.data_ptr<double>();
  arguments.edge_gradient = nullptr;
  arguments.descriptor_gradient2 = descriptor_gradient2.data_ptr<float>();
  arguments.moment_gradient2 = moment_gradient.data_ptr<float>() + run * (widths.moment_width + 2);
  arguments.edge_gradient2 = nullptr;
  if (has_spin) {
    arguments.spin_gradient = spin_gradient.data_ptr<float>();
    arguments.edge_spin_gradient = edge_spin_gradient.data_ptr<float>();
  }
  for (long begin = 0; begin < node_count; begin += run) {
    Arguments tile = arguments;
    tile.node_count = std::min(run, node_count - begin);
    tile.node_begin = begin;
    tile.destination_row_ptr += begin;
    tile.state += begin * (widths.moment_width + 2);
    tile.descriptor_gradient += begin * widths.output_width;
    tile.descriptor_gradient2 += begin * widths.output_width;
    tile.charge_weights += begin;
    tile.energy_seed += begin;
    tile.clear_padding = false;
    dispatch(channels, true, tile, at::cuda::getCurrentCUDAStream());
  }
  return {edge_gradient, spin_gradient,
          edge_spin_gradient};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
dpa4c_graph_compress_backward(torch::Tensor descriptor_gradient,
                                   torch::Tensor descriptor_gradient2,
                                   torch::Tensor charge_weights, torch::Tensor energy_seed,
                              torch::Tensor state,
                              torch::Tensor edge_vec,
                              torch::Tensor edge_index,
                              torch::Tensor edge_mask,
                              torch::Tensor destination_order,
                              torch::Tensor destination_row_ptr,
                              torch::Tensor atype,
                              torch::Tensor table,
                              torch::Tensor pair_film,
                              torch::Tensor pair_mixing,
                              torch::Tensor type_embedding,
                              torch::Tensor readout_matrices,
                              torch::Tensor coupling_meta,
                              torch::Tensor coupling_entry,
                              torch::Tensor coupling_value,
                              torch::Tensor output_mean,
                              torch::Tensor output_inv_std,
                              torch::Tensor spin,
                              torch::Tensor spin_pair,
                              torch::Tensor spin_type,
                              bool canonical,
                              int64_t lmax,
                              double table_stride,
                              double table_max,
                              double rcut,
                              double eps,
                              double degree_floor) {
  return dpa4c_graph_compress_backward_impl(
      descriptor_gradient, descriptor_gradient2, charge_weights, energy_seed, state, edge_vec, edge_index, edge_mask,
      destination_order, destination_row_ptr, atype, table, pair_film,
      pair_mixing, type_embedding, readout_matrices, coupling_meta,
      coupling_entry, coupling_value, output_mean, output_inv_std, spin,
      spin_pair, spin_type, canonical, lmax, table_stride, table_max, rcut, eps,
      degree_floor, false);
}

TORCH_LIBRARY_FRAGMENT(ERSTREAM_DPA_NAMESPACE, library) {
  library.def(
      "dpa4c_graph_compress(Tensor edge_vec, Tensor edge_index, "
      "Tensor edge_mask, Tensor destination_order, "
      "Tensor destination_row_ptr, Tensor atype, Tensor table, "
      "Tensor pair_film, Tensor pair_mixing, Tensor type_embedding, "
      "Tensor readout_matrices, Tensor coupling_meta, Tensor coupling_entry, "
      "Tensor coupling_value, Tensor output_mean, Tensor output_inv_std, "
      "Tensor spin, Tensor spin_pair, Tensor spin_type, "
      "bool canonical, int lmax, float table_stride, float table_max, "
      "float rcut, float eps, float degree_floor) "
      "-> (Tensor descriptor, Tensor state)");
  library.impl("dpa4c_graph_compress", torch::kCUDA, &dpa4c_graph_compress);
  library.def(
      "dpa4c_graph_compress_backward(Tensor descriptor_gradient, Tensor descriptor_gradient2, Tensor charge_weights, Tensor energy_seed, "
      "Tensor state, Tensor edge_vec, Tensor edge_index, Tensor edge_mask, "
      "Tensor destination_order, Tensor destination_row_ptr, Tensor atype, "
      "Tensor table, Tensor pair_film, Tensor pair_mixing, "
      "Tensor type_embedding, Tensor readout_matrices, Tensor coupling_meta, "
      "Tensor coupling_entry, Tensor coupling_value, Tensor output_mean, "
      "Tensor output_inv_std, Tensor spin, Tensor spin_pair, "
      "Tensor spin_type, bool canonical, int lmax, float table_stride, "
      "float table_max, float rcut, float eps, float degree_floor) "
      "-> (Tensor edge_gradient, Tensor spin_gradient, "
      "Tensor edge_spin_gradient)");
  library.impl("dpa4c_graph_compress_backward", torch::kCUDA,
               &dpa4c_graph_compress_backward);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
dpa4c_graph_compress_backward_tile(torch::Tensor descriptor_gradient,
                                   torch::Tensor descriptor_gradient2,
                                   torch::Tensor charge_weights, torch::Tensor energy_seed,
                                   torch::Tensor state,
                                   torch::Tensor edge_vec,
                                   torch::Tensor edge_index,
                                   torch::Tensor edge_mask,
                                   torch::Tensor destination_order,
                                   torch::Tensor destination_row_ptr,
                                   torch::Tensor atype,
                                   torch::Tensor table,
                                   torch::Tensor pair_film,
                                   torch::Tensor pair_mixing,
                                   torch::Tensor type_embedding,
                                   torch::Tensor readout_matrices,
                                   torch::Tensor coupling_meta,
                                   torch::Tensor coupling_entry,
                                   torch::Tensor coupling_value,
                                   torch::Tensor output_mean,
                                   torch::Tensor output_inv_std,
                                   torch::Tensor spin,
                                   torch::Tensor spin_pair,
                                   torch::Tensor spin_type,
                                   bool canonical,
                                   int64_t lmax,
                                   double table_stride,
                                   double table_max,
                                   double rcut,
                                   double eps,
                                   double degree_floor,
                                   bool reuse_state, int64_t tile_begin, int64_t tile_count,
torch::Tensor force_accum, torch::Tensor born_accum, torch::Tensor virial_accum, int64_t edge_vector_base=0) {
  const Payload payload{edge_index,
                        edge_mask,
                        destination_order,
                        destination_row_ptr,
                        atype,
                        table,
                        pair_film,
                        pair_mixing,
                        type_embedding,
                        readout_matrices,
                        coupling_meta,
                        coupling_entry,
                        coupling_value,
                        output_mean,
                        output_inv_std,
                        spin,
                        spin_pair,
                        spin_type,
                        canonical,
                        lmax,
                        table_stride,
                        table_max,
                        rcut,
                        eps,
                        degree_floor};
  const bool has_spin = spin.dim() == 2;
  const long node_count = destination_row_ptr.numel() - 1;
  // The destination row pointer defines the node axis; the type table must
  // describe exactly that axis, or the two disagree on how many nodes exist.
  TORCH_CHECK(
      atype.size(0) == destination_row_ptr.numel() - 1,
      "dpa4c_graph_compress_backward: atype and destination_row_ptr describe "
      "different node counts");
  const int channels = static_cast<int>(type_embedding.size(1));
  const Dimensions widths =
      profile_dimensions(channels, static_cast<int>(lmax), has_spin);
  TORCH_CHECK(edge_vec.is_cuda(),
              "dpa4c_graph_compress_backward: edge_vec must be a CUDA tensor");
  const c10::cuda::CUDAGuard device_guard(edge_vec.device());
  TORCH_CHECK(state.is_cuda() && state.device() == edge_vec.device() &&
                  state.is_contiguous() &&
                  state.scalar_type() == torch::kFloat32 &&
                  state.sizes() ==
                      torch::IntArrayRef({tile_count, widths.moment_width + 2}),
              "dpa4c_graph_compress_backward: invalid saved state");
  TORCH_CHECK(
      descriptor_gradient.is_cuda() &&
          descriptor_gradient.device() == edge_vec.device() &&
          descriptor_gradient.numel() == tile_count * widths.output_width,
      "dpa4c_graph_compress_backward: invalid descriptor gradient");
  TORCH_CHECK(tile_begin >= 0 && tile_count > 0 && tile_count <= ERSTREAM_DPA_NODE_TILE_LIMIT &&
      tile_begin <= node_count && tile_count <= node_count - tile_begin,
      "invalid reverse tile range");
  TORCH_CHECK(descriptor_gradient.is_contiguous() &&
      descriptor_gradient.scalar_type() == torch::kFloat32 &&
      descriptor_gradient.sizes() == torch::IntArrayRef({tile_count, widths.output_width}),
      "Born cotangent must be a contiguous local tile");
  TORCH_CHECK(descriptor_gradient2.is_cuda() &&
      descriptor_gradient2.device() == edge_vec.device() && descriptor_gradient2.is_contiguous() &&
      descriptor_gradient2.scalar_type() == torch::kFloat32 &&
      descriptor_gradient2.sizes() == torch::IntArrayRef({tile_count, widths.output_width}),
      "energy cotangent must be a contiguous local tile");
  for (const auto& value : {force_accum, born_accum, virial_accum})
    TORCH_CHECK(value.is_cuda() && value.device() == edge_vec.device() &&
        value.is_contiguous() && value.scalar_type() == torch::kFloat64,
        "reverse accumulators must be contiguous same-device FP64");
  TORCH_CHECK(force_accum.sizes() == torch::IntArrayRef({node_count, 3}) &&
      born_accum.sizes() == torch::IntArrayRef({node_count, 3, 3}) &&
      virial_accum.sizes() == torch::IntArrayRef({tile_count, 9}),
      "invalid full-system reverse accumulators");
  TORCH_CHECK(!force_accum.is_alias_of(born_accum) &&
      !force_accum.is_alias_of(virial_accum) && !born_accum.is_alias_of(virial_accum),
      "reverse accumulators must have independent storage");
  TORCH_CHECK(charge_weights.is_cuda() && charge_weights.device() == edge_vec.device()
      && charge_weights.scalar_type() == torch::kFloat64 && charge_weights.is_contiguous()
      && charge_weights.numel() == node_count, "invalid charge weights");
  TORCH_CHECK(energy_seed.is_cuda() && energy_seed.device() == edge_vec.device()
      && energy_seed.scalar_type() == torch::kFloat32 && energy_seed.is_contiguous()
      && energy_seed.numel() == node_count, "invalid energy seed");
  auto float_options = edge_vec.options().dtype(torch::kFloat32);
  // Every absent output receives its own allocation. The schema declares three
  // unannotated results, so returning one empty tensor in two slots would
  // introduce an alias the schema does not describe, which is undefined under
  // functionalization for all three inputs rather than only for spin.
  const auto absent = [&float_options] {
    return torch::empty({0}, float_options);
  };
  if (node_count == 0) {
    if (has_spin) {
      return {torch::zeros_like(edge_vec),
              torch::empty({node_count, 3}, float_options),
              torch::empty(edge_vec.sizes(), float_options)};
    }
    return {torch::zeros_like(edge_vec), absent(), absent()};
  }
  auto descriptor_gradient_float =
      descriptor_gradient.to(torch::kFloat32).contiguous();
  auto edge_vec_float = edge_vec.to(torch::kFloat32).contiguous();
  TORCH_CHECK(channels == 32 && lmax == 2 && !has_spin && !reuse_state, "dual backward requires C32 L2 no spin and retained state");
  auto edge_gradient = force_accum;
  // The moment cotangent has exactly the layout of the saved state, so an
  // inference caller that no longer needs the state can reuse its storage.
  const long run = tile_count;
  auto moment_gradient = torch::empty({2 * run, widths.moment_width + 2}, float_options);
  // The on-site magnetic gradient closes in the node kernel; the neighbour
  // part is emitted per edge and reduced onto source nodes by the shared edge
  // assembly, which already walks the source CSR for the conservative force.
  auto spin_gradient =
      born_accum;
  auto edge_spin_gradient =
      virial_accum;
  auto weighted_gradient = torch::empty({run, widths.output_width}, float_options);
  Arguments arguments =
      build_arguments(payload, edge_vec_float, channels, widths);
  TORCH_CHECK(canonical && (edge_vector_base == -1 || (edge_vector_base>=0 && edge_vector_base<=edge_index.size(1) && edge_vec.size(0)<=edge_index.size(1)-edge_vector_base)), "invalid canonical edge vector slice");
  arguments.edge_vector_base = edge_vector_base;
  arguments.edge_count = edge_index.size(1);
  arguments.charge_weights = charge_weights.data_ptr<double>();
  arguments.energy_seed = energy_seed.data_ptr<float>();
  arguments.weighted_gradient = weighted_gradient.data_ptr<float>();
  arguments.descriptor_gradient = descriptor_gradient_float.data_ptr<float>();
  arguments.state = state.data_ptr<float>();
  arguments.moment_gradient = moment_gradient.data_ptr<float>();
  arguments.born_accum = spin_gradient.data_ptr<double>();
  arguments.force_accum = edge_gradient.data_ptr<double>();
  arguments.virial_partial = edge_spin_gradient.data_ptr<double>();
  arguments.tile_virial = true;
  arguments.edge_gradient = nullptr;
  arguments.descriptor_gradient2 = descriptor_gradient2.data_ptr<float>();
  arguments.moment_gradient2 = moment_gradient.data_ptr<float>() + run * (widths.moment_width + 2);
  arguments.edge_gradient2 = nullptr;
  if (has_spin) {
    arguments.spin_gradient = spin_gradient.data_ptr<float>();
    arguments.edge_spin_gradient = edge_spin_gradient.data_ptr<float>();
  }
  for (long begin = tile_begin; begin < tile_begin + tile_count; begin += run) {
    Arguments tile = arguments;
    tile.node_count = tile_count;
    tile.node_begin = begin;
    tile.destination_row_ptr += begin;
    // State is explicitly tile-local; never offset by the global node index.
    // Both fitting cotangents are tile-local; global node offsets apply only to graph readers.
    // Energy VJP is tile-local; all other node-indexed readers remain global.
    tile.charge_weights += begin;
    tile.energy_seed += begin;
    tile.clear_padding = false;
    dispatch(channels, true, tile, at::cuda::getCurrentCUDAStream());
  }
  return {edge_gradient, spin_gradient,
          edge_spin_gradient};
}

TORCH_LIBRARY_FRAGMENT(ERSTREAM_DPA_NAMESPACE, library) {
  library.def("dpa4c_graph_compress_backward_tile(Tensor born_d, Tensor energy_d, "
    "Tensor charge_weights, Tensor energy_seed, Tensor state, Tensor edge_vec, "
    "Tensor edge_index, Tensor edge_mask, Tensor destination_order, Tensor destination_row_ptr, "
    "Tensor atype, Tensor table, Tensor pair_film, Tensor pair_mixing, Tensor type_embedding, "
    "Tensor readout_matrices, Tensor coupling_meta, Tensor coupling_entry, Tensor coupling_value, "
    "Tensor output_mean, Tensor output_inv_std, Tensor spin, Tensor spin_pair, Tensor spin_type, "
    "bool canonical, int lmax, float table_stride, float table_max, float rcut, float eps, "
    "float degree_floor, bool reuse_state, int tile_begin, int tile_count, "
    "Tensor(a!) force_accum, Tensor(b!) born_accum, Tensor(c!) virial_accum, int edge_vector_base=0) "
    "-> (Tensor(a!), Tensor(b!), Tensor(c!))");
  library.impl("dpa4c_graph_compress_backward_tile", torch::kCUDA, &dpa4c_graph_compress_backward_tile);
}

std::tuple<torch::Tensor, torch::Tensor> dpa4c_graph_compress_forward_tile(
    torch::Tensor edge_vec,
    torch::Tensor edge_index,
    torch::Tensor edge_mask,
    torch::Tensor destination_order,
    torch::Tensor destination_row_ptr,
    torch::Tensor atype,
    torch::Tensor table,
    torch::Tensor pair_film,
    torch::Tensor pair_mixing,
    torch::Tensor type_embedding,
    torch::Tensor readout_matrices,
    torch::Tensor coupling_meta,
    torch::Tensor coupling_entry,
    torch::Tensor coupling_value,
    torch::Tensor output_mean,
    torch::Tensor output_inv_std,
    torch::Tensor spin,
    torch::Tensor spin_pair,
    torch::Tensor spin_type,
    bool canonical,
    int64_t lmax,
    double table_stride,
    double table_max,
    double rcut,
    double eps,
    double degree_floor, int64_t tile_begin, int64_t tile_count, int64_t edge_vector_base=0) {
  const Payload payload{edge_index,
                        edge_mask,
                        destination_order,
                        destination_row_ptr,
                        atype,
                        table,
                        pair_film,
                        pair_mixing,
                        type_embedding,
                        readout_matrices,
                        coupling_meta,
                        coupling_entry,
                        coupling_value,
                        output_mean,
                        output_inv_std,
                        spin,
                        spin_pair,
                        spin_type,
                        canonical,
                        lmax,
                        table_stride,
                        table_max,
                        rcut,
                        eps,
                        degree_floor};
  const long node_count = destination_row_ptr.numel() - 1;
  // The destination row pointer defines the node axis; the type table must
  // describe exactly that axis, or the two disagree on how many nodes exist.
  TORCH_CHECK(atype.size(0) == destination_row_ptr.numel() - 1,
              "dpa4c_graph_compress: atype and destination_row_ptr describe "
              "different node counts");
  const int channels = static_cast<int>(type_embedding.size(1));
  const Dimensions widths =
      profile_dimensions(channels, static_cast<int>(lmax), spin.dim() == 2);
  TORCH_CHECK(edge_vec.is_cuda(),
              "dpa4c_graph_compress: edge_vec must be a CUDA tensor");
  const c10::cuda::CUDAGuard device_guard(edge_vec.device());
  TORCH_CHECK(channels == 32 && lmax == 2 && spin.numel() == 0, "moment replay requires C32/L2 non-spin");
  TORCH_CHECK(tile_begin >= 0 && tile_count >= 0 && tile_count <= ERSTREAM_DPA_NODE_TILE_LIMIT && tile_begin <= node_count && tile_count <= node_count-tile_begin, "invalid moment tile range");
  auto options = edge_vec.options().dtype(torch::kFloat32);
  auto descriptor = torch::empty({tile_count, widths.output_width}, options);
  auto state = torch::empty({tile_count, widths.moment_width + 2}, options);
  if (tile_count == 0) {
    return {descriptor, state};
  }
  auto edge_vec_float = edge_vec.to(torch::kFloat32).contiguous();
  Arguments arguments =
      build_arguments(payload, edge_vec_float, channels, widths);
  TORCH_CHECK(canonical && (edge_vector_base == -1 || (edge_vector_base>=0 && edge_vector_base<=edge_index.size(1) && edge_vec.size(0)<=edge_index.size(1)-edge_vector_base)), "invalid canonical edge vector slice");
  arguments.edge_vector_base = edge_vector_base;
  arguments.edge_count = edge_index.size(1);
  arguments.node_count = tile_count;
  arguments.node_begin = tile_begin;
  arguments.destination_row_ptr += tile_begin;
  arguments.descriptor = descriptor.data_ptr<float>();
  arguments.state_out = state.data_ptr<float>();
  dispatch(channels, false, arguments, at::cuda::getCurrentCUDAStream());
  return {descriptor, state};
}

TORCH_LIBRARY_FRAGMENT(ERSTREAM_DPA_NAMESPACE, library) {
  library.def("dpa4c_graph_compress_forward_tile(Tensor edge_vec, Tensor edge_index, Tensor edge_mask, Tensor destination_order, Tensor destination_row_ptr, Tensor atype, Tensor table, Tensor pair_film, Tensor pair_mixing, Tensor type_embedding, Tensor readout_matrices, Tensor coupling_meta, Tensor coupling_entry, Tensor coupling_value, Tensor output_mean, Tensor output_inv_std, Tensor spin, Tensor spin_pair, Tensor spin_type, bool canonical, int lmax, float table_stride, float table_max, float rcut, float eps, float degree_floor, int tile_begin, int tile_count, int edge_vector_base=0) -> (Tensor descriptor, Tensor state)");
  library.impl("dpa4c_graph_compress_forward_tile", torch::kCUDA, &dpa4c_graph_compress_forward_tile);
}

// Host ABI reports the value compiled into this library, independently of receipts.
extern "C" int64_t erstream_dpa_node_tile_limit() {
  return ERSTREAM_DPA_NODE_TILE_LIMIT;
}
extern "C" const char* erstream_dpa_registration_namespace() {
  return ERSTREAM_DPA_STRING(ERSTREAM_DPA_NAMESPACE);
}
