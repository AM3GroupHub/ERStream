# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""GPU-direct (NCCL) communication for the one-process-per-GPU tiled evaluators (single node).

Rank 0 is the evaluator's main process (cuda:0), ranks 1..W-1 are its spawned workers (cuda:rank). The process group
is the default torch.distributed group, initialised through a fresh file:// store in the node-local temp directory,
eagerly (device_id) so that every rank joins at construction. Small control messages (step kind, flags, sizes) stay
on the multiprocessing queues; every N-sized array moves with NCCL:
  broadcast(src=0)  positions, dE/dq, topology arrays
  reduce(SUM, dst=0) per-rank full-length buffers with the rank's owner energies/charges (disjoint owners, so the
                     sum is exact: x + 0 = x) and its scattered forces / Born pieces (summation order changes).
Rank 0 waits for a reduce by polling the work handle and the error queue, so a worker failure raises on rank 0
instead of hanging inside a collective.
"""
import datetime
import os
import tempfile
import time
import uuid

import torch
import torch.distributed as dist


def new_init_path():
    return os.path.join(tempfile.gettempdir(), f'fftlr-nccl-{os.getpid()}-{uuid.uuid4().hex}')


class Comm:
    def __init__(self, rank, world, path, timeout_s=900, device=None, profile=None):
        if dist.is_initialized():
            raise RuntimeError("comm='nccl' needs the default torch.distributed group, which is already initialised")
        self.rank, self.world, self.path = int(rank), int(world), path
        self.dev = torch.device(device or f'cuda:{rank}')
        dist.init_process_group('nccl', init_method='file://' + path, rank=self.rank, world_size=self.world,
                                timeout=datetime.timedelta(seconds=float(timeout_s)), device_id=self.dev)
        self.broken = False
        prof = profile
        if prof is not None:
            prof.bind(self, {'bcast': 'broadcast_transfer_wait', 'reduce': 'reduce_enqueue',
                             'wait': 'collective_wait'})

    def bcast(self, t):
        work = dist.broadcast(t, src=0, async_op=True)
        self.wait(work, getattr(self, "check", None))
        return t

    def reduce(self, t):
        """In-place SUM onto rank 0 (asynchronous; on rank 0 pass the handle to wait())."""
        return dist.reduce(t, dst=0, op=dist.ReduceOp.SUM, async_op=True)

    def wait(self, work, check=None, every=1e-3):
        """Block the host until `work` completes, calling check() (raises on worker failure) about every `every` s."""
        last = time.perf_counter()
        while not work.is_completed():
            now = time.perf_counter()
            if check is not None and now - last > every:
                check(); last = now
            time.sleep(2e-5)
        work.wait()

    def close(self):
        try:
            if self.broken:
                dist.distributed_c10d._abort_process_group()
            else:
                dist.destroy_process_group()
        finally:
            if self.rank == 0:
                try:
                    os.remove(self.path)
                except OSError:
                    pass
