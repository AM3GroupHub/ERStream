# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Error reporting and parent-side shutdown for persistent workers."""
import queue
import traceback


def worker_entry(run, rank, cfg, inq, outq):
    try:
        from erstream.runtime import configure_caches
        devices = cfg.get('devices') if isinstance(cfg, dict) else None
        configure_caches(devices[rank] if devices else f'rank{rank}')
        run(rank, cfg, inq, outq)
    except BaseException:
        outq.put(('error', rank, traceback.format_exc()))
        # Flush the traceback before the process exits; do not print secondary
        # teardown exceptions that can obscure the original failure.
        outq.close()
        outq.join_thread()


class WorkerProtocol:
    def publish_charge_sign(self, sign):
        """Publish each changed global root decision outside device collectives."""
        if sign is None or getattr(self, '_published_charge_sign', None) == sign:
            return
        for rank in range(1, self.W):
            self.inqs[rank].put(('charge_sign', sign))
        for _ in range(1, self.W):
            _, rank, value = self._get('charge_sign')
            if value != sign:
                raise RuntimeError(f'worker {rank} charge_sign disagrees with root')
        self._published_charge_sign = sign

    def _message(self, msg):
        if msg[0] == 'error':
            if not getattr(self, '_first_error', None):
                self._first_error = f'worker {msg[1]} failed:\n{msg[2]}'
            raise RuntimeError(self._first_error)
        return msg

    def _get(self, expect):
        while True:
            try:
                pending = getattr(self, '_pending_messages', [])
                msg = pending.pop(0) if pending else self.outq.get(timeout=0.1)
                self._message(msg)
                if msg[0] != expect:
                    raise RuntimeError(f'expected {expect}, got {msg[0]}')
                return msg
            except queue.Empty:
                self._check_workers()

    def _check_workers(self):
        if getattr(self, '_first_error', None):
            raise RuntimeError(self._first_error)
        while True:
            try:
                msg = self._message(self.outq.get_nowait())
                if not hasattr(self, '_pending_messages'):
                    self._pending_messages = []
                self._pending_messages.append(msg)
            except queue.Empty:
                break
        for w, p in enumerate(self.procs, 1):
            if p.exitcode is not None:
                # The worker flushes its error queue before exit. Allow the
                # queue reader to observe the final message before a generic error.
                try:
                    self._message(self.outq.get(timeout=0.1))
                except queue.Empty:
                    pass
                raise RuntimeError(f'worker {w} exited (code {p.exitcode})')

    def _failed(self):
        if self.comm is not None:
            self.comm.broken = True
        try:
            self.close()
        except Exception:
            pass

    def close(self):
        comm = self.comm
        broken = comm is not None and comm.broken
        for w in range(1, self.W):
            self.inqs[w].put(('stop',))
        # Abort outstanding collectives before joining workers blocked in NCCL.
        if broken:
            try:
                comm.close()
            except Exception:
                pass
        if comm is not None and not broken:
            try:
                comm.close()
            except Exception:
                pass
        for p in self.procs:
            if p.pid is None:
                continue
            p.join(timeout=1 if broken else 5)
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)
        self.comm = None
