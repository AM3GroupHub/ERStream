# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Fixed-cell DPA spatial ranks, with explicit host queues and root PME.

The local forward follows the DPA4C-ER plugin driver launch phase. Reverse
and pair-BEC operations call its pinned helpers directly. No MACE model API,
native-compiler fallback, process group, or hidden single-device retry.
"""
import queue
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.multiprocessing as mp

from erstream.multigpu.protocol import WorkerProtocol, worker_entry


def selected_devices(value):
    """Resolve only explicit, distinct CUDA ordinals, without probing CUDA."""
    if type(value) is int:
        value = list(range(value)) if value > 0 else []
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError('DPA ranks require an explicit nonempty devices list/count; no all')
    devices = []
    for item in value:
        if type(item) is int and item >= 0:
            item = f'cuda:{item}'
        if item == 'cuda':
            item = 'cuda:0'
        if isinstance(item, str) and item.isdecimal():
            item = f'cuda:{int(item)}'
        if not isinstance(item, str) or not item.startswith('cuda:') or not item[5:].isdecimal():
            raise ValueError('DPA ranks require explicit CUDA ordinals')
        devices.append(f'cuda:{int(item[5:])}')
    if len(set(devices)) != len(devices):
        raise ValueError('DPA ranks require distinct devices')
    return devices


def _host(value):
    return value.detach().cpu().numpy().copy()


class _NodeFrame:
    """A partition addressed in its own node numbering (``ids`` is the identity).

    The pinned reverse helpers size their outputs by the atom count they are
    given and scatter through ``part.views(...)['ids'/'owned']``. Handing them
    this frame makes every buffer node-sized; the caller maps nodes to atoms
    with the real partition's ``ids``. Only ``n_node``, ``n_owned`` and
    ``views`` are read by those helpers.
    """
    def __init__(self, part, device, dtype):
        self.n_node, self.n_owned = part.n_node, part.n_owned
        ids = torch.arange(part.n_node, device=device, dtype=torch.int64)
        self._views = {'ids': ids, 'owned': ids[:part.n_owned]}
        self._key = (str(torch.device(device)), dtype)

    def views(self, device, dtype=torch.float64):
        if (str(torch.device(device)), dtype) != self._key:
            raise RuntimeError('DPA node frame requested on a different device/dtype')
        return self._views


class LocalPartition:
    """Keep exactly one rank's local graph alive between forward and reverse."""
    def __init__(self, model, device, atype, charge_spin, *, device_outputs=False):
        from deepmd_lr.nvalchemi import driver
        driver.require_one_hop(model, "ERStream spatial ranks")
        if (getattr(model, "has_multipoles", False) or getattr(model, "has_charge_envelope", False)
                or getattr(model, "zbl", None) is not None):
            raise ValueError("ERStream spatial ranks support charge-only DPA4C models without ZBL or a charge envelope")
        self.d = driver
        self.model, self.device = model, torch.device(device)
        self.atype, self.charge_spin = atype, charge_spin
        self.launched = None
        # Rank workers return host arrays through queues; an in-process caller
        # (sequential tiles) keeps results on the device.
        self._out = (lambda value: value.detach()) if device_outputs else _host

    def receipt(self):
        record = dict(device=str(self.device), compressed=self.d._is_compressed(self.model),
                      parameter_dtypes=sorted({str(p.dtype) for p in self.model.parameters()}))
        if self.device.type == 'cuda':
            record.update(current_device=torch.cuda.current_device(),
                          gpu_name=torch.cuda.get_device_name(self.device),
                          capability=list(torch.cuda.get_device_capability(self.device)))
        return record

    def forward(self, part, coord, virial):
        d, local, device = self.d, self.model, self.device
        dtype = torch.float64
        with d._current_device(device):
            condition = d._condition_on(local, self.charge_spin, device, dtype)
            eps = strain = None
            if virial:
                eps, strain = d._symmetric_strain(dtype, device)
            graph, nt, nodes = d.partition_graph(
                part, coord, self.atype, float(local.get_rcut()), device, dtype,
                requires_grad=True, strain=strain, with_csr=d._is_compressed(local))
            nn, nl = part.counts_on(device)
            with local._capturing_backbone(nt) as captured:
                out = local.forward_common_lower_graph(
                    nt, nn, nl, graph.edge_index, graph.edge_vec, graph.edge_mask,
                    destination_order=graph.destination_order,
                    destination_row_ptr=graph.destination_row_ptr,
                    source_order=graph.source_order, source_row_ptr=graph.source_row_ptr,
                    destination_sorted=graph.destination_sorted, charge_spin=condition)
            cap = contacts = None
            if d._usable_capture(captured):
                raw, envelope, contacts = d.charges_from_capture(local, captured, nt, part.n_owned)
                cap = captured['edge_vec']
            else:
                raw, envelope = d.partition_charges(local, graph, nt, part.n_owned, condition)
            nlist = part.neighbor_list_on(device)
            if nlist is not None and hasattr(nlist, 'status') and bool(nlist.status[:2].any()):
                raise RuntimeError('DPA rank neighbor capacity overflow; no truncated result/retry')
            self.launched = d._Launched(part, out, raw, nodes, eps, graph, cap, envelope, contacts)
            payload = dict(energy=self._out(out['energy'].reshape(-1)[:part.n_owned]),
                           raw=self._out(raw), force=self._out(out['energy_derv_r'].reshape(part.n_node, 3)))
            if virial:
                payload['virial'] = self._out(out['energy_derv_c_redu'].reshape(3, 3))
            return payload

    def reverse(self, dq, born, virial):
        """Charge-response force, pair-BEC edge term and virial of the launched partition.

        ``dq`` is the global ``dE/dq`` (host array or device tensor). Outputs
        are in the partition's node frame, owned then ghost (``part.views()['ids']``
        order): the caller scatter-adds them onto global atoms. Nothing here is
        sized by the system, so a tile's reverse costs only its own nodes.
        """
        if self.launched is None:
            raise RuntimeError('DPA rank reverse without forward')
        dev, dt = self.device, torch.float64
        part = self.launched.part
        try:
            with self.d._current_device(dev):
                if isinstance(dq, torch.Tensor):
                    weights = dq.detach().to(device=dev, dtype=dt)[part.views(dev, dt)['owned']]
                else:
                    weights = torch.as_tensor(np.asarray(dq, dtype=np.float64)[part.owned], device=dev, dtype=dt)
                # The pinned helpers address atoms through ``part.views``; in the
                # node frame those are the identity, so their outputs are node-sized.
                launched = self.launched._replace(part=_NodeFrame(part, dev, dt))
                run = SimpleNamespace(home=dev, dtype=dt, n_atoms=part.n_node,
                                      compute_virial=virial, merged=False, hops=1)
                grads = None
                result = {}
                if born:
                    # Only the edge term here; root adds projected q_i I once.
                    z, grads = self.d._born_charges_partitioned(
                        run, [launched], torch.zeros(part.n_node, device=dev, dtype=dt), 1.0)
                    result['born'] = self._out(z)
                force, v = self.d._charge_response_force(
                    run, [launched], weights, born_grads=grads)
                result['force'] = self._out(force)
                if virial:
                    result['virial'] = self._out(v)
                return result
        finally:
            self.launched = None


def _production_local(rank, cfg):
    from .backend import load_model
    dev = cfg['devices'][rank]
    torch.cuda.set_device(dev)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    model, metadata = load_model(cfg['path'], device=dev, precision=cfg['precision'],
                                head=cfg['head'], backend_options=cfg['settings'])
    if metadata['checkpoint_sha256'] != cfg['checkpoint_sha256']:
        raise ValueError('DPA worker checkpoint changed after root load')
    compress = cfg['settings'].get('compress', 0.01)
    if compress:
        model.enable_compression(table_stride_1=compress, charge_spin=cfg['charge_spin'])
    return LocalPartition(model, dev, cfg['atype'], cfg['charge_spin'])


def _worker(rank, cfg, inq, outq):
    worker_entry(_worker_impl, rank, cfg, inq, outq)


def _worker_impl(rank, cfg, inq, outq):
    from erstream.backends.session import hook_ownership
    with hook_ownership('dpa4c'):
        local = cfg.get('_local_factory', _production_local)(rank, cfg)
        part = None
        outq.put(('ready', rank, local.receipt()))
        while True:
            msg = inq.get()
            if msg[0] == 'stop':
                return
            if msg[0] == 'topology':
                part = msg[1]
                outq.put(('topology', rank))
            elif msg[0] == 'forward':
                outq.put(('forward', rank, local.forward(part, msg[1], msg[2])))
            elif msg[0] == 'reverse':
                outq.put(('reverse', rank, local.reverse(*msg[1:])))
            else:
                raise ValueError('unknown DPA rank command: ' + str(msg[0]))


class SpatialRanks(WorkerProtocol):
    """One persistent process per selected GPU; root is rank zero.

    The private factory argument supports the CPU queue harness only. The
    public backend always uses the verified checkpoint loader on CUDA.
    """
    def __init__(self, model, atype, cell, cfg, *, local_factory=None):
        self.model, self.atype = model, np.asarray(atype, dtype=np.int64).copy()
        self.cell = np.asarray(cell, dtype=np.float64).copy()
        self.home = next(model.parameters()).device
        self.charge_spin = tuple(cfg['charge_spin'])
        self.eps_inf, self.skin = cfg['eps_inf'], cfg['skin']
        self.compute_born = self.compute_virial = False
        self.W, self.timeout = len(cfg['devices']), cfg.get('rank_timeout_s', 120)
        self.comm, self.procs, self.inqs = None, [], [None]
        self._closed, self._parts = False, None
        self.rebuilds, self.results, self.last = 0, {}, {}
        self._reference = None
        ctx = mp.get_context('spawn')
        self.outq = ctx.Queue()
        try:
            from deepmd_lr.nvalchemi import driver
            self.d = driver
            self.term = model.long_range_energy_for(self.cell, (True, True, True), None)
            self.term.check_cell = False
            self.term.set_k_vectors(torch.as_tensor(self.cell, dtype=torch.float64, device=self.home))
            factory = local_factory or _production_local
            if local_factory:
                cfg = dict(cfg, _local_factory=local_factory)
                self.local = factory(0, cfg)
            else:
                compress = cfg['settings'].get('compress', 0.01)
                if compress:
                    model.enable_compression(table_stride_1=compress, charge_spin=self.charge_spin)
                self.local = LocalPartition(model, self.home, self.atype, self.charge_spin)
            for rank in range(1, self.W):
                inq = ctx.Queue()
                self.inqs.append(inq)
                process = ctx.Process(target=_worker, args=(rank, cfg, inq, self.outq), daemon=True)
                self.procs.append(process)
                process.start()
            self.rank_receipts = {0: self.local.receipt()}
            for _ in self.procs:
                _, rank, record = self._get('ready')
                self.rank_receipts[rank] = record
            for rank, record in self.rank_receipts.items():
                if record['device'] != str(cfg['devices'][rank]):
                    raise RuntimeError('DPA worker device placement disagrees with requested rank')
        except BaseException:
            self.close()
            raise

    def _get(self, expect):
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            try:
                return self._checked(self.outq.get(timeout=0.1), expect)
            except queue.Empty:
                for rank, process in enumerate(self.procs, 1):
                    if process.exitcode is not None:
                        raise RuntimeError(f'DPA worker {rank} exited ({process.exitcode})')
        raise TimeoutError(f'DPA rank timeout waiting for {expect}')

    def _checked(self, message, expect):
        self._message(message)
        if message[0] != expect:
            raise RuntimeError(f'expected {expect}, got {message[0]}')
        return message

    def set_compute_virial(self, flag):
        self.compute_virial = bool(flag)

    def _topology(self, coord):
        if self._reference is not None and np.linalg.norm(coord - self._reference, axis=1).max() * 2 < self.skin:
            return
        from deepmd_lr.nvalchemi.partition import partition_system
        self._parts = partition_system(coord, self.cell, float(self.model.get_rcut()), self.W, skin=self.skin)
        owners = np.concatenate([p.owned for p in self._parts])
        if not np.array_equal(np.sort(owners), np.arange(len(coord))):
            raise RuntimeError('DPA rank ownership must cover every atom exactly once')
        for rank in range(1, self.W):
            self.inqs[rank].put(('topology', self._parts[rank]))
        for _ in self.procs:
            self._get('topology')
        self._reference = coord.copy()
        self.rebuilds += 1

    def __call__(self, positions):
        if self._closed:
            raise RuntimeError('DPA spatial ranks are closed')
        try:
            return self._evaluate(positions)
        except BaseException:
            self.results = {}
            self.close()
            raise

    def _evaluate(self, positions):
        coord = np.asarray(_host(positions) if isinstance(positions, torch.Tensor) else positions, dtype=np.float64)
        n, dev, dt = len(self.atype), self.home, torch.float64
        if coord.shape != (n, 3) or not np.isfinite(coord).all():
            raise ValueError('positions must be finite N x 3 coordinates')
        self._topology(coord)
        virial, born = self.compute_virial, self.compute_born
        for rank in range(1, self.W):
            self.inqs[rank].put(('forward', coord, virial))
        payloads = {0: self.local.forward(self._parts[0], coord, virial)}
        for _ in self.procs:
            _, rank, payload = self._get('forward')
            payloads[rank] = payload
        energy = torch.zeros(n, device=dev, dtype=dt)
        raw = torch.zeros_like(energy)
        force = torch.zeros((n, 3), device=dev, dtype=dt)
        v = torch.zeros((3, 3), device=dev, dtype=dt)
        for rank, part in enumerate(self._parts):
            item = payloads[rank]
            ids = part.views(dev, dt)
            energy[ids['owned']] = torch.as_tensor(item['energy'], device=dev, dtype=dt)
            raw[ids['owned']] = torch.as_tensor(item['raw'], device=dev, dtype=dt)
            force.index_add_(0, ids['ids'], torch.as_tensor(item['force'], device=dev, dtype=dt))
            if virial:
                v += torch.as_tensor(item['virial'], device=dev, dtype=dt)
        lr = self.d._long_range_global(self.model, torch.as_tensor(coord, device=dev, dtype=dt),
            self.cell, raw, dev, dt, compute_virial=virial, atype=self.atype,
            charge_spin=self.charge_spin, term=self.term)
        dq = _host(lr['dE_dq'])
        for rank in range(1, self.W):
            self.inqs[rank].put(('reverse', dq, born, virial))
        reverse = {0: self.local.reverse(dq, born, virial)}
        for _ in self.procs:
            _, rank, payload = self._get('reverse')
            reverse[rank] = payload
        z = torch.zeros((n, 3, 3), device=dev, dtype=dt) if born else None
        for rank, part in enumerate(self._parts):
            item = reverse[rank]
            ids = part.views(dev, dt)['ids']
            force.index_add_(0, ids, torch.as_tensor(item['force'], device=dev, dtype=dt))
            if born:
                z.index_add_(0, ids, torch.as_tensor(item['born'], device=dev, dtype=dt))
            if virial:
                v += torch.as_tensor(item['virial'], device=dev, dtype=dt)
        return self._assemble(energy, raw, force, v, z, lr, virial, born)

    def _assemble(self, energy, raw, force, v, z, lr, virial, born):
        dev, dt = self.home, torch.float64
        result = dict(lr, energy=energy.sum() + lr['energy_long_range'],
                      energy_short_range=energy.sum(), raw_charge=raw,
                      atom_energy=energy + lr['atom_energy_long_range'], force=force + lr['force_long_range'])
        if virial:
            result['virial'] = v + lr['virial_long_range']
        factor = self.d.screening_factor(self.eps_inf)
        if born:
            result['born_charge'] = (z + lr['charge'][:, None, None] * torch.eye(3, device=dev, dtype=dt)) * factor
        result['charge'] = lr['charge'] * factor
        if any(not bool(torch.isfinite(value).all()) for value in result.values()):
            raise FloatingPointError('non-finite DPA spatial rank output')
        self.results = {key: value.detach() for key, value in result.items()}
        self.last = self._summary()
        return float(result['energy']), result['force']

    def _summary(self):
        return dict(ranks=self.W, comm='queue', pme='root', rebuilds=self.rebuilds,
                    rank_nodes=[p.n_node for p in self._parts])

    def close(self):
        if self._closed:
            return
        self._closed = True
        for inq in self.inqs[1:]:
            inq.put(('stop',))
        for process in self.procs:
            if process.pid is None:
                continue
            process.join(timeout=2)
            if process.is_alive():
                process.terminate()
                process.join(timeout=2)
            if process.is_alive():
                process.kill()
                process.join()
        for q in [*self.inqs[1:], self.outq]:
            q.cancel_join_thread()
            q.close()
        self._parts = self._reference = None
        if hasattr(self, 'local'):
            self.local.launched = None
        self.results = {}
