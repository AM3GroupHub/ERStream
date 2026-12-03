# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Compile private producer lowerings against the installed 0.5.0 sources on CPU.

These checks exercise source contracts, never launch a CUDA kernel. Numerical
execution of the generated programs is covered by the separate GPU gate.
"""
import ast
import inspect
from pathlib import Path
import textwrap

import pytest

pytest.importorskip('deepmd_lr')
pytest.importorskip('nvalchemiops')
pytest.importorskip('triton')


def source(function):
    return textwrap.dedent(inspect.getsource(inspect.unwrap(function)))


def test_installed_producers_and_private_apis():
    from erstream.backends.dpa4c.compat.toolkit_ops import require_installed, producer_source
    from nvalchemiops.torch import spline
    from nvalchemiops.torch.interactions.electrostatics import pme
    from nvalchemiops.neighbors.cell_list import launchers
    from nvalchemiops.torch.neighbors.neighbor_utils import allocate_cell_list
    from nvalchemiops.torch._warp_op_helpers import scoped_torch_warp_stream
    from nvalchemiops.interactions.electrostatics import pme_factory
    assert require_installed()['version'] == '0.5.0'
    for module, name in [(pme, '_pme_reciprocal_space_impl'), *[
            (spline, name) for name in ('_spread_forward_launch', '_batch_spread_forward_launch',
                '_gather_with_force_forward_launch', '_batch_gather_with_force_forward_launch')]]:
        assert producer_source(getattr(module, name), name)[1] == '0.5.0'
    assert spline._PER_ORDER_SPREAD_KERNELS
    assert callable(scoped_torch_warp_stream) and callable(allocate_cell_list)
    assert callable(pme_factory._make_convolve_kernel)
    assert callable(launchers.get_query_cell_list_kernel)


def test_pme_lowering_chain(tmp_path):
    from nvalchemiops.torch.interactions.electrostatics import pme
    from erstream.backends.dpa4c.runtime_ops import (
        sto_pme_plan as planner, dpa4clr_bounded_fft as bounded,
        dpa4clr_donated_fft as donation, dpa4clr_fused_spectrum as fusion,
        dpa4clr_padded_fft as padded, dpa4clr_inverse_arena as arena,
        dpa4clr_pme_cached_force_alias as alias, dpa4clr_pme_unit_gradient as unit,
    )
    with bounded.bounded_pme_fft():
        planner.lower_lifetimes(pme._pme_reciprocal_space_impl, tmp_path / 'pme.py')
    generated = (tmp_path / 'pme_bounded_fft.py').read_text()
    donation.prove_last_use(generated)
    convolve = source(pme._pme_convolve_forward)
    assert 'convolved_real = torch.empty_like(mesh_fft_real)' in convolve
    assert 'torch.view_as_complex(convolved_real)' in convolve
    padded.prove_mesh_last_use((tmp_path / 'pme.py').read_text())
    fused, _ = fusion.lower_source(generated)
    arena.lower_source(fused)
    alias.prove_fresh_force(source(pme._pme_reciprocal_space_impl))
    alias.lower_forward(source(pme._PMEReciprocalCachedFirstGrad.forward))
    unit.prove_cached_backward(source(pme._PMEReciprocalCachedFirstGrad.backward))


@pytest.mark.parametrize('batched', [False, True])
def test_spline_lowering_chain(batched):
    from nvalchemiops.torch import spline
    from erstream.backends.dpa4c.runtime_ops import (
        dpa4clr_padded_fft as padded, dpa4clr_inverse_arena as arena,
        dpa4clr_pme_force_buffer as force,
    )
    prefix = '_batch' if batched else ''
    spread = getattr(spline, prefix + '_spread_forward_launch' if batched else '_spread_forward_launch')
    padded.lower_spread(source(spread), batched=batched)
    gather = getattr(spline, prefix + '_gather_with_force_forward_launch' if batched else '_gather_with_force_forward_launch')
    force.lower_force_output(arena.lower_gather(source(gather)))


def test_plugin_pme_and_force_ownership_sources():
    from deepmd_lr.lr.term import LongRangeEnergy
    from deepmd_lr.nvalchemi import driver
    from erstream.backends.dpa4c.runtime_ops import (
        dpa4clr_single_system_pme as single, dpa4clr_miller_liveness as miller,
        dpa4clr_pme_unit_gradient as unit, dpa4clr_pme_force_flow as flow,
        dpa4clr_charge_mask_cache as mask,
    )
    single.lower_source(source(LongRangeEnergy.forward))
    single.prove_pme_source(source(LongRangeEnergy._pme))
    miller.lower_source(source(LongRangeEnergy._k_vectors_for))
    miller.audit_module(inspect.getsource(inspect.getmodule(LongRangeEnergy)))
    global_source = source(driver._long_range_global)
    from .test_multigpu import model_fixture
    model = model_fixture()
    mask.prove_mask_sources(source(driver.charge_mask), source(model.atomic_model.make_atom_mask))
    unit.prove_unit_seed(global_source)
    lowered = flow.lower_global(mask.lower_mask_source(global_source))
    compile(lowered, '<owned-global>', 'exec')
    with pytest.raises(ValueError):
        flow.lower_global(global_source.replace('return out', "leak = grads['coord']\n    return out"))


def test_head_primer_source_identity(tmp_path):
    from deepmd_lr.nvalchemi.evaluator import DistributedEvaluator
    from erstream.backends.dpa4c.compat.toolkit_ops import registry
    from erstream.backends.dpa4c.runtime_ops import sto_pme_plan as planner
    from erstream.backends.dpa4c.runtime_ops import dpa4clr_charge_mask_cache as mask
    with planner.pme_plan(tmp_path, prime_heads=True):
        assert mask.prove_head_primer(DistributedEvaluator.__call__) == registry()['head_primer_sha256']
        with pytest.raises(ValueError, match='primer source changed'):
            mask.prove_head_primer(lambda: None)


def test_neighbor_lowering_chain():
    from deepmd_lr.nvalchemi import nlist
    from nvalchemiops.neighbors.cell_list import kernels
    from erstream.backends.dpa4c.runtime_ops import (
        sto_destination_graph as destination, sto_minimal_graph as minimal,
        dpa4clr_direct_csr as direct, dpa4clr_source_row as row,
        dpa4clr_csr_node_liveness as liveness, dpa4clr_spatial_direct_query as spatial,
        dpa4clr_segmented_edges as segmented, dpa4clr_graph_layout as layout,
        dpa4clr_prefix_mask as prefix, dpa4clr_edge_reserve as reserve,
        dpa4clr_edge_slack as slack, dpa4clr_graph_capacity_guard as capacity,
        dpa4clr_lane_periodic_packets as packets, dpa4clr_byte_image_packets as byte,
    )
    with minimal.discard_edge_shift_copy(index32=True), layout.canonical_identity_elision():
        producer = destination.generate(Path(nlist.__file__))
    producer = direct.lower_producer(producer)
    producer = liveness.lower_source(producer)
    producer = row.lower_producer(producer)
    producer = prefix.lower(producer)
    producer = slack.lower(reserve.lower_source(producer))
    producer = capacity.lower(producer)
    compile(producer, '<neighbor-producer>', 'exec')
    compile(segmented.lower_producer(producer), '<segmented-producer>', 'exec')
    kernel = direct.generate_kernel(Path(kernels.__file__).read_text())
    row.lower_query(kernel)
    segmented.lower_query(packets.lower_packets(row.lower_query(kernel)))
    byte.lower_packet_program(segmented.packet_program(Path(packets.__file__).read_text()))
    spatial.lower_kernel(Path(kernels.__file__).read_text())
    # Count/fill and overflow are retained in the compiled producer.
    assert 'count_only=True' in producer and 'count_only=False' in producer
    assert '(self.num_neighbors != self._counts).any()' in producer
    ast.parse(producer)
