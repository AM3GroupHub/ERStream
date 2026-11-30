# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Matrix-free fixed-cell curvature and mass-weighted low-frequency modes."""
from dataclasses import dataclass
import copy
import math

import numpy as np
import torch


def finite_difference_hvp(ev, v, *, method='fd', step=1e-3, require_fp64=True):
    if method != 'fd':
        raise ValueError('only method=fd is supported; solver wrappers have no double backward')
    if not math.isfinite(step) or step <= 0:
        raise ValueError('step must be finite and positive')
    if ev.efield is not None:
        raise ValueError('HVP requires energy-derived forces without an external field')
    if require_fp64 and any(p.is_floating_point() and p.dtype != torch.float64 for p in ev.model.parameters()):
        raise ValueError('HVP requires an fp64 evaluator; mixed precision needs require_fp64=False')
    v = torch.as_tensor(v, device=ev.home, dtype=torch.float64).detach()
    if v.shape != (ev.n_atoms, 3) or not bool(torch.isfinite(v).all()):
        raise ValueError('v must be finite with shape (N, 3)')
    norm = torch.linalg.vector_norm(v)
    if not bool(torch.isfinite(norm)):
        raise ValueError('v norm must be finite')
    if norm == 0:
        return torch.zeros_like(v)
    backend = ev.ev
    if backend._ref is None:
        raise RuntimeError('evaluate the reference geometry before requesting an HVP')
    r = ev._positions
    delta = step * (v / norm)
    points = [r + delta, r - delta, r + delta / 2, r - delta / 2]
    # Preparation must match __call__ before checking the cached topology.
    if ev.slab:
        from erstream.core.slab import prepare_slab
        points = [prepare_slab(p, ev.cell, ev.pbc, cutoff=ev.model.get_rcut() + backend.skin)[0]
                  for p in points]
    expected_born = ev.compute_born or ev.next_born
    if bool(backend.born) != bool(expected_born) or any(backend._need_rebuild(p) for p in [r, *points]):
        raise ValueError('HVP displacement needs a neighbour-list rebuild; refresh the reference or increase skin')
    solver = getattr(backend.term, 'solver', None)
    if solver is not None and solver.chosen_method(ev.n_atoms) == 'split':
        fft = solver.split
        if fft.box is None:
            raise ValueError('evaluate the split solver at the reference geometry first')
        inside = fft.inside(r)
        if int((~inside).sum()) > fft.max_outside_fraction * len(r):
            raise ValueError('HVP requires a split mesh that will not replan')
        for p in points:
            if not torch.equal(fft.inside(p), inside):
                raise ValueError('HVP displacement crosses the split mesh boundary')
            a = torch.floor((p[inside] - fft.box['origin']) / fft.spacing)
            b = torch.floor((r[inside] - fft.box['origin']) / fft.spacing)
            if not torch.equal(a, b):
                raise ValueError('HVP displacement crosses a split assignment knot; reduce step')
    # Displaced calls use the backend directly: public forces, positions and
    # host result wrappers are never overwritten. No reference force is needed
    # by a central difference, and no tile graph or mesh is copied.
    backend_state = backend.__dict__.copy()
    ts = backend.tileset()
    tile_state = ts.__dict__.copy()
    metrics = copy.deepcopy(ts.metrics)
    bucket_state = copy.deepcopy(ts.bucket_state.__dict__)
    plan = copy.deepcopy(ev.plan)
    notes = None if backend.notes is None else list(backend.notes)
    solver_states = []
    if solver is not None:
        solver_states = [(obj, obj.__dict__.copy()) for obj in
                         [solver, getattr(solver, 'split', None), getattr(solver, 'exact', None)] if obj is not None]
    import mace_er.lr.term as term_module
    from erstream.solvers.lean_pme import lean_pme_reciprocal_space
    previous_pme = term_module.pme_reciprocal_space
    term_module.pme_reciprocal_space = getattr(backend, '_pme_callable', lean_pme_reciprocal_space)
    energies = []
    try:
        def difference(a, b, h):
            energy, plus = backend(a)
            energies.append(torch.as_tensor(energy, device=r.device))
            plus = plus.clone()
            energy, minus = backend(b)
            energies.append(torch.as_tensor(energy, device=r.device))
            if backend.rebuilds != backend_state['rebuilds']:
                raise RuntimeError('topology changed during HVP')
            return -(plus - minus) / (2 * h)
        coarse = difference(points[0], points[1], step)
        fine = difference(points[2], points[3], step / 2)
        result = ((4 * fine - coarse) / 3) * norm
        if not bool(torch.isfinite(result).all() & torch.isfinite(torch.stack(energies)).all()):
            raise FloatingPointError('non-finite force difference or energy during HVP')
        return result
    finally:
        term_module.pme_reciprocal_space = previous_pme
        ts.__dict__.clear()
        ts.__dict__.update(tile_state)
        ts.metrics = metrics
        ts.bucket_state.__dict__.clear()
        ts.bucket_state.__dict__.update(bucket_state)
        for obj, saved in solver_states:
            obj.__dict__.clear()
            obj.__dict__.update(saved)
        backend.__dict__.clear()
        backend.__dict__.update(backend_state)
        if notes is not None:
            backend.notes[:] = notes
        if ev.plan is not None:
            ev.plan.clear()
            ev.plan.update(plan)


def rigid_basis(positions, masses, isolated):
    """Orthonormal mass-weighted translations and, for clusters, rotations."""
    r = np.asarray(positions, dtype=np.float64)
    m = np.asarray(masses, dtype=np.float64)
    root = np.sqrt(m)[:, None]
    vectors = [(root * np.broadcast_to(e, r.shape)).ravel() for e in np.eye(3)]
    if isolated:
        centered = r - np.sum(m[:, None] * r, axis=0) / m.sum()
        vectors.extend((root * np.cross(e, centered)).ravel() for e in np.eye(3))
    u, s, _ = np.linalg.svd(np.stack(vectors, axis=1), full_matrices=False)
    return u[:, s > max(s[0] * 1e-12, np.finfo(float).tiny)]


@dataclass
class ModeResult:
    frequencies: np.ndarray
    modes: np.ndarray
    eigenvalues: np.ndarray
    residuals: np.ndarray
    hvp_calls: int
    force_calls: int
    solver: str = ''
    iterations: int = 0
    preconditioner_calls: int = 0
    operator_asymmetry: float = 0.0


class ModeConvergenceError(RuntimeError):
    """A finite iteration budget ended above tolerance; result retains evidence."""

    def __init__(self, result, tolerance):
        self.result = result
        super().__init__(f'mode residual {result.residuals.max():.3e} exceeds tolerance {tolerance:.3e}; '
                         f'{result.hvp_calls} HVPs used')


def lowest_modes(ev, k, masses=None, *, step=1e-3, tol=1e-8, maxiter=None,
                 ncv=None, seed=0, require_fp64=True, solver='auto', dense_threshold=3000,
                 preconditioner=None, preconditioner_rank=32, preconditioner_floor=1e-3):
    """Lowest algebraic eigenpairs of projected M^-1/2 H M^-1/2.

    Auto assembles a dense projected Hessian when 3N <= dense_threshold;
    otherwise it uses preconditioned block LOBPCG. Set solver='dense' or
    'iterative' to override selection. tol is an absolute residual tolerance.
    ncv sets the iterative block size (including optional extra trial modes).
    Frequencies are signed cm^-1; Cartesian modes have unit mass norm in amu.
    """
    from scipy.linalg import qr, eigh
    from scipy.sparse.linalg import LinearOperator, aslinearoperator, lobpcg
    from ase import units
    import warnings
    m = np.asarray(ev.masses() if masses is None else masses, dtype=np.float64)
    if m.shape != (ev.n_atoms,) or not np.isfinite(m).all() or np.any(m <= 0):
        raise ValueError('masses must be finite positive amu with shape (N,)')
    if not math.isfinite(tol) or tol <= 0:
        raise ValueError('tol must be finite and positive')
    if solver not in ('auto', 'dense', 'iterative'):
        raise ValueError('solver must be auto, dense or iterative')
    if not isinstance(dense_threshold, (int, np.integer)) or dense_threshold < 0:
        raise ValueError('dense_threshold must be a nonnegative integer')
    if not isinstance(preconditioner_rank, (int, np.integer)) or preconditioner_rank < 0:
        raise ValueError('preconditioner_rank must be a nonnegative integer')
    if not math.isfinite(preconditioner_floor) or not 0 < preconditioner_floor <= 1:
        raise ValueError('preconditioner_floor must be in (0, 1]')
    if maxiter is not None and (not isinstance(maxiter, (int, np.integer)) or maxiter < 1):
        raise ValueError('maxiter must be a positive integer')
    rigid = rigid_basis(ev.positions.cpu().numpy(), m, ev.isolated)
    size, rank = rigid.shape
    dim = size - rank
    selected = 'dense' if solver == 'auto' and size <= dense_threshold else solver
    if selected == 'auto':
        selected = 'iterative'
    if not isinstance(k, (int, np.integer)) or not 0 < k <= dim:
        raise ValueError('k must be between one and the non-rigid dimension')
    if dim == 1:
        selected = 'dense'
    if selected == 'iterative' and 5*k > dim:
        raise ValueError('iterative LOBPCG requires at least 5*k non-rigid dimensions; use the dense solver')
    # At most six reflectors represent the rigid complement without storing
    # an O(N^2) null-space basis on the iterative path.
    reflectors, tau = qr(rigid, mode='raw')[0]
    householder = [np.r_[1., reflectors[j+1:, j]] for j in range(rank)]

    def rotate(x, transpose=False):
        y = x.copy()
        order = range(rank) if transpose else range(rank - 1, -1, -1)
        for j in order:
            v = householder[j]
            y[j:] -= tau[j] * v * np.dot(v, y[j:])
        return y

    scale = np.repeat(m ** -.5, 3)
    calls = 0

    def matvec(x):
        nonlocal calls
        full = rotate(np.r_[np.zeros(rank), np.asarray(x).reshape(dim)])
        hv = ev.hessian_vector_product((scale * full).reshape(-1, 3), step=step, require_fp64=require_fp64)
        calls += 1
        return rotate(scale * hv.detach().cpu().numpy().ravel(), transpose=True)[rank:]

    def matmat(x):
        # The tiled engine evaluates one geometry at a time. Stream columns
        # to retain its tile/solver memory bound rather than replicating graphs.
        return np.column_stack([matvec(v) for v in x.T]) if x.shape[1] else np.empty((dim, 0))

    op = LinearOperator((dim, dim), matvec=matvec, matmat=matmat, dtype=np.float64)
    iterations, preconditioner_calls, asymmetry = 0, 0, 0.0
    if selected == 'dense':
        columns = np.empty((dim, dim), order='F')
        unit = np.zeros(dim)
        for j in range(dim):
            unit[j] = 1.
            columns[:, j] = matvec(unit)
            unit[j] = 0.
        asymmetry = float(np.max(np.abs(columns-columns.T)))
        values, vectors = eigh((columns+columns.T)*.5, subset_by_index=(0, k-1))
        # Residuals use the unsymmetrized assembled operator. No extra force
        # calls are needed, and an antisymmetric FD error remains visible.
        residuals = np.linalg.norm(columns @ vectors - vectors*values, axis=0)
    else:
        block = min(k+min(k, 4), dim//5) if ncv is None else ncv
        if not isinstance(block, (int, np.integer)) or not k <= block <= dim//5:
            raise ValueError('ncv must satisfy k <= ncv <= non-rigid dimension / 5')
        rng = np.random.default_rng(seed)
        inverse = None
        if preconditioner is not None:
            if callable(preconditioner):
                inverse = LinearOperator((dim, dim), matvec=preconditioner, matmat=preconditioner, dtype=np.float64)
            else:
                inverse = aslinearoperator(preconditioner)
            if inverse.shape != (dim, dim):
                raise ValueError('preconditioner must act in the non-rigid coordinates')
        elif preconditioner_rank:
            sketch = min(preconditioner_rank, dim//3)
            samples = matmat(rng.normal(size=(dim, sketch)))
            q, singular, _ = np.linalg.svd(samples, full_matrices=False)
            retained = singular > max(float(singular[0])*1e-12, np.finfo(float).tiny)
            q = q[:, retained]
            aq = matmat(q)
            coarse = q.T @ aq
            lam, directions = eigh((coarse+coarse.T)*.5)
            q = q @ directions
            radius = float(np.max(np.abs(lam), initial=0.))
            if radius:
                floor = max(preconditioner_floor*radius, np.finfo(float).eps*radius)
                # Damp positive stiff directions; leave negative curvature
                # on the low-end scale so unstable modes remain accessible.
                correction = 1./np.maximum(lam, floor) - 1./floor

                def apply_inverse(x):
                    weighted = correction if x.ndim == 1 else correction[:, None]
                    return x/floor + q @ (weighted*(q.T @ x))

                inverse = LinearOperator((dim, dim), matvec=apply_inverse, matmat=apply_inverse, dtype=np.float64)
            preconditioner_calls = calls
        x = qr(rng.normal(size=(dim, block)), mode='economic')[0]
        # SciPy returns its best iterate with warnings on budget exhaustion.
        # Use an explicit residual check and exception carrying that result.
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='(?s)Exited .*', category=UserWarning)
            values, vectors, history = lobpcg(op, x, M=inverse, largest=False, tol=tol,
                maxiter=100 if maxiter is None else maxiter, retResidualNormsHistory=True)
        order = np.argsort(values)[:k]
        values, vectors = values[order], vectors[:, order]
        iterations = max(0, len(history)-2)
        residuals = np.array([np.linalg.norm(matvec(v)-w*v) for w, v in zip(values, vectors.T)])
    modes = np.stack([(scale * rotate(np.r_[np.zeros(rank), v])).reshape(-1, 3) for v in vectors.T])
    conversion = math.sqrt(units._e / (units._amu * 1e-20)) / (2 * math.pi * units._c * 100)
    frequencies = np.sign(values) * np.sqrt(np.abs(values)) * conversion
    result = ModeResult(frequencies, modes, values, residuals, calls, 4*calls,
                        selected, iterations, preconditioner_calls, asymmetry)
    if selected == 'iterative' and np.any(residuals > tol):
        raise ModeConvergenceError(result, tol)
    return result
