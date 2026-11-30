# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Owner-pruned MACE(-LR) forward for depth-ordered tiles (generic in channels, L, elements, cutoff; depends on T only).

Tile nodes are ordered by graph depth from the owners (erstream.core.tiles), edges by destination. Interaction layer t
(1..T) is needed only on nodes of depth <= T - t (last layer: owners; layer T-1: owners + ring 1; ...), so per layer
  input   the previous layer's node features (layer 1: the embedding of every tile node)
  edges   the prefix whose destination has depth <= T - t (sources have depth <= T - t + 1 = previous output)
  output  the interaction's message and skip connection cut to that node prefix, then the product basis
          (symmetric contraction) on that prefix only
and the readouts, scale/shift, E0, pair repulsion and the charge head run on the owners only. Owner outputs are the
same arithmetic as the stock forward (scatter sums over the same edges), so they agree to round-off.

Hook: the model's forward_graph (MACEER.forward_graph, which the engine's forward_graph calls after its own dtype
handling of the edge vectors) is shadowed by an instance attribute that runs the pruned recomposition of
mace_er.model.graph.short_range_block when a plan is set, and the stock method otherwise. It engages only if the
model has the expected submodules, no joint embedding, receptive hops == num_interactions and latent charges, and
only after a numerical self-check on a sub-tile (first 2048 owners) of the first real tile (owner energies, raw charges and the gradient of a random
owner combination w.r.t. the edge vectors against the stock forward). Otherwise the stock forward is used
(exact either way) and report() says why.
"""
import threading

import torch

_CTX = threading.local()       # _CTX.plan: (m_in per layer, m_out per layer, edges per layer) or None
_REQUIRED = ('atomic_energies_fn', 'node_embedding', 'spherical_harmonics', 'radial_embedding', 'interactions',
             'products', 'readouts', 'scale_shift', 'charge_readouts', 'lr_q_prefactor')


def _block_flag(block, name):
    try:
        from mace_er.model.locality import block_flag
    except Exception:
        return None
    return block_flag(block, name)


def _charge_heads(model, heads):
    index = getattr(model, 'lr_charge_head_index', None)
    return heads if index is None else index[heads]


def pruned_forward_graph(model, node_attrs, edge_index, vectors, head=0):
    """MACEER.forward_graph (energy and raw charges) restricted to the plan's node/edge prefixes; owner rows only."""
    from mace_er.model.graph import head_tensor
    m_in, m_out, n_e = _CTX.plan
    n = node_attrs.shape[0]
    n0 = m_out[-1]
    dev = node_attrs.device
    heads = head_tensor(model, head, n, dev)
    h0 = heads[:n0]
    a0 = torch.arange(n0, device=dev)
    lengths = torch.linalg.vector_norm(vectors, dim=1, keepdim=True)
    node_e0 = model.atomic_energies_fn(node_attrs[:n0])[a0, h0]
    node_feats = model.node_embedding(node_attrs)
    edge_attrs = model.spherical_harmonics(vectors)
    edge_feats, cutoff = model.radial_embedding(lengths, node_attrs, edge_index, model.atomic_numbers)
    if hasattr(model, 'pair_repulsion'):
        pair = model.pair_repulsion_fn(lengths, node_attrs, edge_index, model.atomic_numbers)[:n0]
    else:
        pair = torch.zeros_like(node_e0)
    envelope = None
    if any(_block_flag(b, 'takes_envelope') for b in model.interactions):
        envelope = cutoff if cutoff is not None else model.radial_embedding.cutoff_fn(lengths)
    feats_own = []
    for i, (interaction, product) in enumerate(zip(model.interactions, model.products)):
        mi, mo, ne = m_in[i], m_out[i], n_e[i]
        extra = {'envelope': envelope[:ne]} if _block_flag(interaction, 'takes_envelope') else {}
        msg, sc = interaction(node_attrs=node_attrs[:mi], node_feats=node_feats, edge_attrs=edge_attrs[:ne],
                              edge_feats=edge_feats[:ne], edge_index=edge_index[:, :ne].contiguous(),
                              cutoff=None if cutoff is None else cutoff[:ne], first_layer=(i == 0), lammps_class=None,
                              lammps_natoms=(0, 0), **extra)
        node_feats = product(node_feats=msg[:mo], sc=None if sc is None else sc[:mo], node_attrs=node_attrs[:mo])
        feats_own.append(node_feats[:n0])
    es = [pair]
    for i, readout in enumerate(model.readouts):
        es.append(readout(feats_own[-1 if len(model.readouts) == 1 else i], h0)[a0, h0])
    inter = model.scale_shift(torch.sum(torch.stack(es, dim=0), dim=0), h0)
    q = model.charge_readouts(feats_own, _charge_heads(model, h0), a0) * model.lr_q_prefactor
    if getattr(model, 'lr_charge_envelope', None) is not None:
        q = q * model.envelope_factors(lengths, node_attrs, edge_index)[:n0]
    return {'node_energy_sr': node_e0.to(inter.dtype) + inter, 'charges_raw': q}


def _hooked(model):
    stock = type(model).forward_graph

    def forward_graph(node_attrs, edge_index, vectors, head=0):
        if getattr(_CTX, 'plan', None) is None:
            return stock(model, node_attrs, edge_index, vectors, head)
        return pruned_forward_graph(model, node_attrs, edge_index, vectors, head)
    return forward_graph


class TileForward:
    """Tile forward: engine.forward_graph, owner-pruned when requested, applicable and verified.

    __call__(node_type, s, d, vec, depth) with depth = nodes per graph depth (owners first, d non-decreasing);
    returns {'energy', 'charge_raw'} whose first depth[0] rows are the owners (only those rows when pruned).
    """

    def __init__(self, eng, hops, prune):
        if prune and not getattr(eng, 'has_long_range', True):
            raise ValueError('short-range owner pruning is not supported; use prune=False')
        self.eng, self.hops, self.want = eng, int(hops), bool(prune)
        self.state = 'off' if not prune else 'pending'
        self.reason = None
        self.check = None
        self.calls = 0
        if prune:
            why = self._applicable()
            if why:
                self.state, self.reason = 'fallback', why
            else:
                model = eng.model
                if 'forward_graph' not in model.__dict__:
                    model.forward_graph = _hooked(model)

    def _applicable(self):
        model = getattr(self.eng, 'model', None)
        if model is None:
            return 'engine has no .model'
        miss = [a for a in _REQUIRED if not hasattr(model, a)]
        if miss:
            return f'model lacks {miss}'
        if hasattr(model, 'joint_embedding'):
            return 'joint embedding'
        if not getattr(self.eng, 'has_long_range', False):
            return 'no latent charges (not an ER/LR model)'
        T = len(model.interactions)
        if len(model.products) != T:
            return 'interactions/products mismatch'
        if self.hops != T:
            return f'receptive hops {self.hops} != num_interactions {T} (strictly local blocks)'
        try:
            from mace_er.model.graph import head_tensor  # noqa: F401
        except Exception as exc:
            return f'mace_er.model.graph.head_tensor unavailable: {exc!r}'
        return None

    def _plan(self, depth, d, n_e=None):
        T = self.hops
        cum = [sum(depth[:k + 1]) for k in range(len(depth))]
        m_out = [cum[T - 1 - t] for t in range(T)]
        m_in = [cum[-1]] + m_out[:-1]
        if n_e is None:
            n_e = torch.searchsorted(d, torch.tensor(m_out, dtype=d.dtype, device=d.device)).tolist()
        return m_in, m_out, n_e

    def _call(self, nt, ei, vec, plan):
        _CTX.plan = plan
        try:
            return self.eng.forward_graph(nt, ei, vec)
        finally:
            _CTX.plan = None

    def _verify(self, nt, ei, vec, plan):
        """Pruned vs stock owner energies, raw charges and edge-vector gradient on one real tile. Tolerance: 1e-10
        relative if every parameter is FP64, else 1e-4; at least 100x the stock-vs-stock repeat (atomics) floor."""
        n0 = plan[1][-1]
        with torch.enable_grad():
            v = vec.detach().clone().requires_grad_(True)
            g = torch.Generator(device=vec.device).manual_seed(7)
            w = torch.rand(n0, generator=g, device=vec.device, dtype=torch.float64)
            outs = []
            for p in (None, None, plan):
                o = self._call(nt, ei, v, p)
                e, q = o['energy'][:n0].double(), o['charge_raw'][:n0].double()
                gr, = torch.autograd.grad((e * w).sum() + (q * w.flip(0)).sum(), v)
                outs.append((e.detach(), q.detach(), gr.detach()))
                del o, e, q, gr
        rel = lambda a, b: float((a - b).abs().max() / b.abs().max().clamp_min(1e-300))
        (e0, q0, g0), (e1, q1, g1), (e2, q2, g2) = outs
        floor = max(rel(e1, e0), rel(q1, q0), rel(g1, g0))
        res = dict(rel_energy=rel(e2, e0), rel_charge=rel(q2, q0), rel_grad=rel(g2, g0), stock_repeat=floor,
                   nodes=int(ei.max()) + 1, owners=n0)
        fp64 = all(p.dtype == torch.float64 for p in self.eng.model.parameters() if p.is_floating_point())
        res['tol'] = max(1e-10 if fp64 else 1e-4, 100 * floor)
        self.check = res
        return max(res['rel_energy'], res['rel_charge'], res['rel_grad']) <= res['tol']

    def __call__(self, nt, s, d, vec, depth, *, n_e=None):
        self.calls += 1
        ei = torch.stack([s, d])
        if self.state in ('off', 'fallback'):
            return self.eng.forward_graph(nt, ei, vec)
        if self.state == 'pending':
            self.verify(nt, s, d, vec, depth)
            if self.state != 'engaged':
                return self.eng.forward_graph(nt, ei, vec)
        plan = self._plan(depth, d, n_e)
        return self._call(nt, ei, vec, plan)

    def verify(self, nt, s, d, vec, depth):
        """Run the self-check on these inputs (a real tile or sub-tile) and set state to engaged or fallback."""
        try:
            ok = self._verify(nt, torch.stack([s, d]), vec, self._plan(depth, d))
            self.state, self.reason = ('engaged', None) if ok else ('fallback', f'self-check failed {self.check}')
        except Exception as exc:
            self.state, self.reason = 'fallback', f'self-check raised {exc!r}'[:300]
        return self.state == 'engaged'

    def report(self):
        return dict(requested=self.want, state=self.state, reason=self.reason, self_check=self.check)
