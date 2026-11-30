# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Exact Born effective charges (symmetrised pair response) for the tiled MACE-ER evaluators.

    Z_i = q_i I + 1/2 sum_j (r_j - r_i) (x) (d q~_j / d r_i + d q~_i / d r_j)       [a, b] = (r_j - r_i)_a d/dr_ib

q_i is the projected (and, if the checkpoint has one, filtered) charge from _long_range_global; q~ are the raw latent
charges; the projection's own derivative is left out, as in mace_er.nvalchemi.born (stock 'pair'). The stock edge
formula is exact for one interaction layer only; here both halves are exact for any receptive field:

  T_i = sum_j (r_j - r_i) (x) d q~_j/d r_i       (how every charge moves when atom i moves)
      = sum_k [ d(sum_j P_ja q~_j)/d r_k  -  P_ka d(sum_j q~_j)/d r_k ]   over tile nodes k of atom i
        -> 4 VJPs per tile over the owner charges (P = position relative to the owner centroid, so the two terms
           do not cancel catastrophically); scattered to atoms with index_add like the forces.
  U_i = sum_j (r_j - r_i) (x) d q~_i/d r_j = sum_e v_ea d q~_i / d v_eb     (edge vectors v_e, translation invariance)
        -> six strain JVPs by default for rotation-invariant raw charges, using U_i = U_i^T.
           ERS_BORN_SYMMETRIC_U=0 restores nine independent lanes, also in spawned workers.
           Models without rotation-invariant raw charges must use the nine-lane opt-out.
           Cotangents are looped: forward-mode AD through the cuEquivariance kernels returns wrong tangents, and
           batched cotangents (is_grads_batched) fail for the VJPs or exhaust memory for the double backward.

  Z_i = q_i I + (T_i + U_i) / 2.     sum_i Z_i = Q I holds identically (acoustic sum rule).

Periodic systems: r_j - r_i is the vector along the edge path, i.e. the infinite-crystal definition. A tile can reach
the same atom through different images (always when a tile spans the cell), so T needs the tile graph unrolled
into (atom, image) nodes (unrolled_tile); U needs only edge vectors and is exact on any graph.
"""
import os

import torch

_B, _O = 64, 32          # image key encoding: components in [-32, 31]
SYMMETRIC_U = os.environ.get('ERS_BORN_SYMMETRIC_U', '1') == '1'   # six passes; explicit 0 restores nine


def _key(atom, img):
    m = img + _O
    return atom * (_B ** 3) + (m[:, 0] * _B + m[:, 1]) * _B + m[:, 2]


def unrolled_tile(owners, src, dst, nimg, hops, return_depths=False, owner_images=None):
    """Tile subgraph whose nodes are (atom, image) pairs: owners first, then the halo by hop.

    Edge e (src, dst, n_e) means v = r_src + n_e @ cell - r_dst; node (dst, m) receives from (src, m + n_e).
    Owners sit at image 0 unless owner_images (n_owners, 3) int64 places them elsewhere. Images only label
    the nodes (edge vectors are image independent), so any owner frame gives the same graph up to node
    sharing; the evaluators pass the primary-cell frame so that a tile's node positions stay compact even
    when raw coordinates have left the cell (see TileSet.rebuild).
    Returns atoms (M,), images (M, 3) int64, local src/dst (E',), global edge ids (E',), n_owners (and, with
    return_depths, the number of nodes per hop depth; edges are grouped by destination in node order).
    """
    dev = src.device
    order = torch.argsort(dst)
    n = max((int(x.max()) + 1 for x in (dst, src, owners) if x.numel()), default=0)
    if owner_images is None:
        owner_images = torch.zeros(len(owners), 3, dtype=torch.int64, device=dev)
    owner_images = owner_images.to(device=dev, dtype=torch.int64)
    if owner_images.shape != (len(owners), 3):
        raise ValueError('owner_images must be (n_owners, 3)')
    # Keys encode images relative to a common origin, so a common lattice offset never narrows the range.
    origin = owner_images[0] if len(owner_images) else owner_images.new_zeros(3)
    reach = int((owner_images - origin).abs().max()) if owner_images.numel() else 0
    bound = hops * (max(abs(int(nimg.min())), abs(int(nimg.max()))) if nimg.numel() else 0) + reach + 1
    base = 2 * bound + 1
    if max(1, n) * base**3 > torch.iinfo(torch.int64).max:
        raise OverflowError('unrolled image key exceeds int64')
    def key(atom, image):
        m = image - origin + bound
        return atom * base**3 + (m[:, 0]*base + m[:, 1])*base + m[:, 2]
    cnt = torch.bincount(dst, minlength=n)
    start = torch.cumsum(cnt, 0) - cnt

    def incoming(atoms):
        deg = cnt[atoms]
        rep = torch.repeat_interleave(torch.arange(len(atoms), device=dev), deg)
        off = torch.arange(len(rep), device=dev) - torch.repeat_interleave(torch.cumsum(deg, 0) - deg, deg)
        return rep, order[start[atoms][rep] + off]

    atoms = [owners]; imgs = [owner_images]
    seen = torch.sort(key(owners, imgs[0])).values
    fa, fi = atoms[0], imgs[0]
    for _ in range(hops):
        rep, e = incoming(fa)
        na, ni = src[e], fi[rep] + nimg[e]
        k, inv = torch.unique(key(na, ni), return_inverse=True)
        first = torch.full((len(k),), len(inv), dtype=torch.int64, device=dev).scatter_reduce_(
            0, inv, torch.arange(len(inv), device=dev), 'amin')
        new = ~torch.isin(k, seen)
        sel = first[new]
        fa, fi = na[sel], ni[sel]
        atoms.append(fa); imgs.append(fi)
        seen = torch.sort(torch.cat([seen, k[new]])).values
    A, I = torch.cat(atoms), torch.cat(imgs)
    keys = key(A, I)
    ks, kp = torch.sort(keys)
    nrecv = sum(len(a) for a in atoms[:-1])                 # receivers: depth <= hops - 1
    rep, e = incoming(A[:nrecv])
    sk = key(src[e], I[rep] + nimg[e])
    pos = torch.searchsorted(ks, sk)
    assert bool((ks[pos.clamp_max(len(ks) - 1)] == sk).all())
    if return_depths:
        return A, I, kp[pos], rep, e, len(owners), [len(a) for a in atoms]
    return A, I, kp[pos], rep, e, len(owners)


def _vjps(q, x, weights):
    """Looped row VJPs of weights (K, n); retain the graph for force backward."""
    return torch.stack([torch.autograd.grad(q, x, grad_outputs=w.to(q.dtype), retain_graph=True)[0] for w in weights])


def tile_pair(q_own, x, vec, P, P_own):
    """Tile contributions to the pair Born tensor (graph is retained for the caller's force backward).

    q_own (n_own,) raw owner charges in the graph; x (M, 3) leaf node positions; vec (E, 3) edge vectors fed to the
    model; P (M, 3) node positions relative to the owner centroid (unrolled images for periodic tiles); P_own its
    owner rows. Returns T (M, 3, 3) per tile node (scatter to atoms) and U (n_own, 3, 3) per owner.
    """
    q = q_own.double() if q_own.dtype != torch.float64 else q_own
    w = torch.cat([torch.ones(1, len(q), dtype=q.dtype, device=q.device), P_own.t().to(q.dtype)])   # (4, n_own)
    g = _vjps(q, x, w).double()                                          # (4, M, 3): S, G_x, G_y, G_z
    T = g[1:].permute(1, 0, 2) - P.double()[:, :, None] * g[0][:, None, :]
    # U_i[a, b] = sum_e v_ea dq_i/dv_eb : JVP along the strain tangent dv_e = v_ea e_b, via d/du <u, J^T ...>
    u = torch.zeros(len(q), dtype=q.dtype, device=q.device, requires_grad=True)
    h, = torch.autograd.grad(q, vec, grad_outputs=u, retain_graph=True, create_graph=True)     # (E, 3) = J^T u
    s = torch.einsum('ea,eb->ab', vec.detach().to(h.dtype), h)
    pairs = [(a, b) for a in range(3) for b in range(3) if b >= a or not SYMMETRIC_U]
    U = torch.empty(len(q), 3, 3, dtype=torch.float64, device=q.device)
    for a, b in pairs:
        U[:, a, b] = torch.autograd.grad(s[a, b], u, retain_graph=True)[0]
        if SYMMETRIC_U and b != a:
            U[:, b, a] = U[:, a, b]
    del h, s, u, g
    return T, U


def assemble(n, charge, node_atoms, T, own_atoms, U, *, segment_plans=None):
    """Z (n, 3, 3) = q I + (T + U) / 2 from the concatenated per-tile pieces (FP64)."""
    Z = torch.zeros(n, 3, 3, dtype=torch.float64, device=charge.device)
    if segment_plans is None:
        Z.index_add_(0, node_atoms, T)
        Z.index_add_(0, own_atoms, U)
    else:
        from erstream.core.pair.segment_sum import segment_add_
        segment_add_(Z, T.detach().contiguous(), segment_plans[0])
        segment_add_(Z, U.detach().contiguous(), segment_plans[1])
    Z *= 0.5
    Z += charge.double()[:, None, None] * torch.eye(3, dtype=torch.float64, device=charge.device)
    return Z


def check_born(born):
    if born not in (None, 'pair'):
        raise ValueError(f"born must be None or 'pair', got {born!r}")
    return born


def apply_field(force, born, efield, eps_inf=1.0):
    """External uniform field E (V/A), as stock mace_er: F_i += Z_i^T E with Z scaled by sqrt(eps_inf).
    Energies are not changed. Returns the new force and the reported (born_charge, field_force)."""
    import math
    s = math.sqrt(float(eps_inf))
    if not s > 0:
        raise ValueError('eps_inf must be positive')
    z = born * s
    e = torch.as_tensor(efield, dtype=z.dtype, device=z.device).reshape(3)
    ff = torch.einsum('iab,a->ib', z, e).to(force.dtype)
    return force + ff.to(force.device), z, ff
