# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Whole-region CUDA graphs; exact ragged preparation stays outside capture.

No CUDA work or device discovery occurs on import. Outputs never borrow a pool.
"""
from contextlib import contextmanager
import gc
import os
import threading
import traceback

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.overrides import TorchFunctionMode
from torch.utils._pytree import tree_leaves

from erstream.core.born import SYMMETRIC_U, tile_pair
from erstream.core.pair.graph_keys import canonical_key
from erstream.core.pair.graph_lifetime import CaptureCache


def enabled():
    value = os.environ.get('ERS_CUDA_GRAPHS', '0')
    if value not in ('0', '1'):
        raise ValueError('ERS_CUDA_GRAPHS must be 0 or 1')
    return value == '1'


def require_applicable(ts, r, single):
    conditions = [(r.device.type == 'cuda', 'CUDA device required'),
                  (getattr(getattr(ts, 'eng', None), 'has_long_range', True), 'long-range model required'),
                  (not single, 'recompute mode required (single=False)'),
                  (ts.buckets, 'model padding_is_inert required'),
                  (not ts.observe_tiles and ts.profile is None, 'tile timing/profiling must be disabled'),
                  (ts.fwd.state in ('off', 'engaged', 'pending'), 'pruning fallback is not capturable'),
                  (getattr(ts, 'pair_schedule', 'multi_hop') in ('multi_hop', 'one_hop'), 'one_hop or multi_hop Z*(pair) method required'),
                  (not torch.is_autocast_enabled(), 'autocast must be disabled')]
    from erstream.core.tiles import PAD_NODES, PAD_EDGES
    conditions.append((PAD_NODES > 0 and PAD_EDGES > 0, 'positive PAD_NODES/PAD_EDGES required'))
    for ok, reason in conditions:
        if not ok:
            raise RuntimeError('ERS_CUDA_GRAPHS: ' + reason)


def model_signature(eng):
    """Process-local identity, storage and version guard; no device value reads."""
    return canonical_key((id(eng), getattr(eng, 'head_index', None),
            tuple((name, id(t), t.data_ptr(), t._version, tuple(t.shape), t.dtype, t.device)
                  for name, t in list(eng.named_parameters()) + list(eng.named_buffers())),
            tuple((name, id(m), m.training) for name, m in eng.named_modules())))


def tensor_spec(t):
    return canonical_key((tuple(t.shape), tuple(t.stride()), t.dtype, t.device))


class StaticBuffers:
    def __init__(self, inputs):
        self.spec = tuple(tensor_spec(t) for t in inputs)
        self.values = tuple(t.detach().clone() for t in inputs)

    def copy(self, inputs):
        if tuple(tensor_spec(t) for t in inputs) != self.spec:
            raise RuntimeError('ERS_CUDA_GRAPHS: static input shape/layout/dtype/device changed')
        with torch.no_grad():
            for target, value in zip(self.values, inputs):
                target.copy_(value)


class NoHostSync(TorchDispatchMode):
    """Adapted Dispatch audit: also reject device-to-host copies and repeat_interleave
    without output_size. CUDA itself remains the authority for opaque kernels.
    """
    def __init__(self, owners=None):
        super().__init__()
        self.owners = owners

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        name = str(func)
        if any(op in name for op in ('_local_scalar_dense', 'nonzero', '_unique', 'unique_dim', 'masked_select', 'bincount', 'aten.equal')):
            raise RuntimeError(f'ERS_CUDA_GRAPHS: residual host sync/dynamic shape: {name}')
        if 'repeat_interleave.Tensor' in name and kw.get('output_size') is None:
            raise RuntimeError(f'ERS_CUDA_GRAPHS: residual host sync: {name} without output_size')
        if 'index.Tensor' in name and any(isinstance(x, torch.Tensor) and x.dtype == torch.bool
                                          for x in args[1]):
            raise RuntimeError(f'ERS_CUDA_GRAPHS: residual host sync: Boolean indexing at {name}')
        if '_to_copy' in name and 'device' in kw and args[0].device.type != torch.device(kw['device']).type:
            raise RuntimeError(f'ERS_CUDA_GRAPHS: residual host transfer: {name}')
        if 'copy_' in name and len(args) >= 2 and isinstance(args[1], torch.Tensor):
            if args[0].device.type != args[1].device.type:
                raise RuntimeError(f'ERS_CUDA_GRAPHS: residual host transfer: {name}')
        result = func(*args, **kw)
        if self.owners is not None:
            # The mode is popped during dispatch: detach cannot reenter this
            # hook. Store only storage owners, never frames, callbacks or mode
            # instances that could form a per-op reference cycle.
            self.owners.extend(t.detach() for t in tree_leaves(result) if isinstance(t, torch.Tensor))
        return result


class NoHostCalls(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        name = getattr(func, '__name__', str(func))
        if name in ('tolist', 'item', 'cpu', 'numpy', '__bool__', '__int__', '__float__'):
            raise RuntimeError(f'ERS_CUDA_GRAPHS: residual host sync/transfer: {name}')
        if name in ('tensor', 'as_tensor', 'new_tensor'):
            target = kw.get('device')
            data = args[1] if name == 'new_tensor' and len(args) > 1 else (args[0] if args else None)
            if target is None:
                target = args[0].device if name == 'new_tensor' and args else torch.get_default_device()
            if torch.device(target).type == 'cuda' and (isinstance(data, (list, tuple)) or hasattr(data, '__array_interface__')):
                raise RuntimeError(f'ERS_CUDA_GRAPHS: residual host transfer: host-data factory {name}')
        return func(*args, **kw)


@contextmanager
def region_audit(owners=None):
    with NoHostSync(owners), NoHostCalls():
        yield


@contextmanager
def sync_audit():
    previous = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode('error')
        with region_audit():
            yield
    finally:
        torch.cuda.set_sync_debug_mode(previous)


def _retain_intermediates():
    """Opt-in diagnostic: root every captured intermediate until teardown.

    Off by default because it prevents intra-capture block reuse and can grow
    the private pool from the region peak to the sum of all intermediates.
    """
    return os.environ.get('ERS_CUDA_GRAPH_RETAIN_INTERMEDIATES', '0') == '1'


@contextmanager
def gc_guard(stream=None):
    """Drain cyclic garbage outside capture; preserve the caller's GC policy.

    Explicit gc.collect() still works with automatic collection disabled, so
    pool storage must additionally have strong owners through replay/teardown.
    """
    previous = gc.isenabled()
    try:
        if stream is not None:
            stream.synchronize()
            gc.collect()
        gc.disable()
        yield
    finally:
        if previous:
            gc.enable()
        else:
            gc.disable()


class GraphEntry:
    """Serial, same-stream replay; each region owns an independent private pool."""
    def __init__(self, forward, reverse, inputs, side=None):
        """Retains side-stream warmup, static copies and separate complete regions;
        with no hard-coded cutoff or capacity budget.
        """
        self.buffers = StaticBuffers(inputs)
        self.stream = torch.cuda.current_stream(inputs[0].device)
        self.side = side if side is not None else torch.cuda.Stream(device=inputs[0].device)
        side = self.side
        side.wait_stream(self.stream)
        self.graphs, self.outputs = [], []
        self.pools = []
        self.owners = []
        self.closed = False
        try:
            with torch.cuda.stream(side), torch.enable_grad():
                for fn in (forward, reverse):
                    with gc_guard(side):
                        for _ in range(3):
                            with sync_audit():
                                fn(*self.buffers.values)
                    self._capture(fn, side)
            self.stream.wait_stream(side)
            self.pool_bytes = sum(segment['total_size'] for pool in self.pools for segment in
                                  torch.cuda.memory_snapshot(mempool_id=pool, include_traces=False))
        except BaseException as exc:
            pending, seen = [exc], set()
            while pending:
                error = pending.pop()
                if error is None or id(error) in seen:
                    continue
                seen.add(id(error))
                traceback.clear_frames(error.__traceback__)
                pending.extend((error.__cause__, error.__context__))
            error = None
            self.stream.wait_stream(side)
            self.close()
            raise
        finally:
            self.stream.wait_stream(side)

    def _capture(self, fn, side):
        # A cache miss in pass2 can replay reverse before forward. Independent
        # pools avoid the shared-pool capture/replay order contract entirely.
        pool = torch.cuda.graph_pool_handle()
        self.pools.append(pool)
        self.graphs.append(torch.cuda.CUDAGraph())
        output = None
        try:
            with gc_guard(side):
                with torch.cuda.graph(self.graphs[-1], pool=pool, stream=side), region_audit(self.owners if _retain_intermediates() else None):
                    output = fn(*self.buffers.values)
            # Retain storage, not a Python autograd graph spanning capture.
            self.outputs.append(tuple(t.detach() for t in output))
        except RuntimeError as exc:
            raise RuntimeError(f'ERS_CUDA_GRAPHS: capture refused; residual sync or unsupported operation: {exc}') from exc
        finally:
            # Exception tracebacks must not keep a successfully returned output
            # alive while the constructor unwinds and reclaims its private pool.
            output = None

    def close(self):
        # Destroy graph executables AND all pool-backed outputs before reclaiming.
        # empty_cache has no pool argument; freed private pools are reclaimed by
        # the device allocator once their last graph/storage reference is gone.
        if self.closed:
            return
        self.stream.synchronize()
        if hasattr(self, "side"):
            self.side.synchronize()
        self.outputs.clear()
        self.owners.clear()
        while self.graphs:
            graph = self.graphs.pop()
            graph.reset()
            del graph
        self.buffers = None
        self.pools.clear()
        self.closed = True
        with torch.cuda.device(self.stream.device):
            torch.cuda.empty_cache()

    def run(self, inputs, reverse):
        if self.closed:
            raise RuntimeError('ERS_CUDA_GRAPHS: entry is closed')
        if torch.cuda.current_stream(inputs[0].device) != self.stream:
            raise RuntimeError('ERS_CUDA_GRAPHS: replay requires the owning CUDA stream')
        with gc_guard():
            self.buffers.copy(inputs)
            self.graphs[int(reverse)].replay()
            return tuple(t.detach().clone() for t in self.outputs[int(reverse)])


class GraphCache(CaptureCache):
    def create_entry(self, forward, reverse, inputs):
        side = self.side_stream(inputs)
        if side is None:
            return GraphEntry(forward, reverse, inputs)
        return GraphEntry(forward, reverse, inputs, side=side)


class GraphSchedule:
    def __init__(self, ts):
        self.ts = ts
        self.cache = GraphCache()
        self.entries = self.cache.entries
        self.signature = model_signature(ts.eng)
        self.lock = threading.Lock()
        self.failed = False

    def evaluate(self, t, dq=None, virial=False):
        """Prepare exact cutoff eagerly; execute AD in bucket-padded order."""
        if not self.lock.acquire(blocking=False):
            raise RuntimeError('ERS_CUDA_GRAPHS: concurrent/reentrant schedule use')
        try:
            if self.failed:
                raise RuntimeError('ERS_CUDA_GRAPHS: schedule poisoned by earlier failure')
            return self._evaluate(t, dq, virial)
        except BaseException as exc:
            self.failed = True
            try:
                self.cache.close()
            except BaseException as cleanup:
                exc.add_note(f'ERS_CUDA_GRAPHS: cache cleanup also failed: {cleanup!r}')
            raise
        finally:
            self.lock.release()

    def _evaluate(self, t, dq, virial):
        from erstream.core.tiles import pad_graph, subtile
        ts, r = self.ts, self.ts.r
        if model_signature(ts.eng) != self.signature:
            raise RuntimeError('ERS_CUDA_GRAPHS: model signature changed; construct a new TileSet')
        if ts.fwd.state == 'pending':
            st = subtile(t, 2048, ts.hops)
            s, d, shift = ts._edges(st, r)
            v = r[st.A][s] - r[st.A][d]
            ts.fwd.verify(ts.nt[st.A], s, d, v if shift is None else v + shift, st.depth)
        require_applicable(ts, r, False)
        s, d, shift = ts._edges(t, r)
        rs = r[t.A]
        if shift is None:
            shift = rs.new_zeros((len(s), 3))
        v = rs[s] - rs[d] + shift
        metadata = ts._step_metadata.setdefault(id(t), {})
        nt, ps, pd, pv, depth = pad_graph(ts.nt[t.A], s, d, v, t.depth, ts.hops, ts.rc,
                                         buckets=ts.bucket_state, tile_key=ts.tile_keys.get(id(t), 0), metadata=metadata)
        ends = tuple(metadata['prune_edges'])
        first_order = ts.pair_schedule == 'one_hop'
        if first_order:
            topology = ts._pair_topologies[id(t)]
            topology.check(t, ts.hops)
        else:
            # General schedules have no rebuild-time T1 proof. Establish the
            # indexed-kernel range guarantee during eager preparation instead.
            if bool(((ps < 0) | (ps >= len(nt)) | (pd < 0) | (pd >= len(nt))).any()):
                raise RuntimeError('ERS_CUDA_GRAPHS: invalid prepared model indices')
        n0, born = t.nown, ts.mode[1]
        # Eager packing uses real layout; captured tensors have bucket shapes.
        node_map = torch.cat([torch.arange(c, device=r.device) + sum(depth[:g])
                              for g, c in enumerate(t.depth)])
        padded_rs = rs.new_zeros((len(nt), 3))
        padded_rs[node_map] = rs
        P = torch.zeros_like(padded_rs)
        if born:
            P[node_map] = ts._P(t, r)
        cot = r.new_zeros(depth[0])
        if dq is not None:
            cot[:n0] = dq[t.A[:n0]]
        owner_mask = torch.arange(depth[0], device=r.device) < n0
        real_edge = torch.cat([torch.cat((torch.ones(b-a, dtype=torch.bool, device=r.device),
                               torch.zeros((ends[ts.hops-1-g] - (ends[ts.hops-g] if g else 0)) - (b-a),
                                           dtype=torch.bool, device=r.device)))
                              for g, (a, b) in enumerate(zip(metadata['edge_starts'][:-1],
                                                           metadata['edge_starts'][1:])) if g < ts.hops])
        padded_shift = pv.new_zeros(pv.shape)
        padded_shift[real_edge] = shift
        far = pv.new_zeros((1, 3)); far[0, 0] = 2 * ts.rc
        inputs = (nt, ps, pd, padded_rs, real_edge, owner_mask, padded_shift, P, cot, far)
        key = canonical_key((self.signature, tuple(depth), ends, born, virial, ts.pair_schedule,
               SYMMETRIC_U, ts.fwd.state, ts.rc, ts.hops,
               tuple(tensor_spec(x) for x in inputs)))

        def forward(nt, ps, pd, rs, real_edge, owner_mask, shift, P, cot, far):
            rs = rs.detach().requires_grad_(True)
            vec = torch.where(real_edge[:, None], rs[ps] - rs[pd] + shift, far)
            from erstream.models.indexed_cueq import prepared_indices
            with prepared_indices():
                out = ts.fwd(nt, ps, pd, vec, depth, n_e=ends)
            e = out['energy'][:depth[0]].double() * owner_mask
            q = out['charge_raw'][:depth[0]].double() * owner_mask
            return rs, vec, e, q

        def forward_only(*args):
            with torch.no_grad():
                _, _, e, q = forward(*args)
            return e, q

        def reverse(*args):
            rs, vec, e, q = forward(*args)
            P, cot = args[7:9]
            result = ()
            if born:
                if first_order:
                    from erstream.core.pair.first_order import prepared_response
                    # The candidate proof was checked eagerly before cache lookup.
                    response = prepared_response(q, vec, torch.stack((args[1], args[2])),
                                                 torch.arange(len(rs), device=rs.device), len(rs))
                    result = response * 2, q.new_zeros(len(q), 3, 3)
                else:
                    result = tile_pair(q, rs, vec, P, P[:depth[0]])
            loss = e.sum() + (q * cot).sum()
            if virial:
                g, gv = torch.autograd.grad(loss, (rs, vec))
                w = -vec.detach().double().T @ gv.detach().double()
                result += (0.5 * (w + w.T),)
            else:
                g, = torch.autograd.grad(loss, rs)
            return (e, q, -g) + result

        result = self.cache.run(key, forward_only, reverse, inputs, dq is not None)
        e, q, *rest = result
        if rest:
            rest[0] = rest[0][node_map]
            if born:
                rest[1] = rest[1][node_map]
                rest[2] = rest[2][:n0]
        return (e[:n0], q[:n0], *rest)

    def pass1(self):
        ts = self.ts
        own, energies, charges = [], [], []
        for t in ts.tiles:
            e, q = self.evaluate(t)
            own.append(t.A[:t.nown]); energies.append(e); charges.append(q)
        ts.subs = []
        return own, energies, charges

    def pass2(self, dq, compute_virial=False, *, force_out=None, born_out=None):
        ts = self.ts
        require_applicable(ts, ts.r, False)
        born = ts.mode[1]
        idx, forces, bp = [], [], ([], [], [], [])
        ts.virial = ts.r.new_zeros(3, 3) if compute_virial else None
        for t in ts.tiles:
            _, _, f, *rest = self.evaluate(t, dq, compute_virial)
            if born:
                T, U = rest[:2]
                own = t.A[:t.nown]
                if born_out is None:
                    for group, value in zip(bp, (t.A, T, own, U)):
                        group.append(value)
                else:
                    born_out[0].index_add_(0, t.A, T)
                    born_out[1][own] = U
            if compute_virial:
                ts.virial += rest[-1]
            if force_out is None:
                idx.append(t.A); forces.append(f)
            else:
                force_out.index_add_(0, t.A, f)
        ts.subs = None
        ts.r = None
        return idx, forces, bp if born else None
