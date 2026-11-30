# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Opt-in session-owned source resolution; legacy API and class dispatch unchanged.

Cost qualification for this executor is separate from legacy cached costs.
Numerical lowering and all original drift/fallback checks remain unchanged.
"""
from contextlib import contextmanager
import stat
from .lr_inference_executor import QualifiedInferenceOptimizer,InferenceSession,_DISPATCH_LOCK


def metadata(path):
    try:
        s=path.lstat()
        return (s.st_dev,s.st_ino,s.st_mode,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
    except FileNotFoundError:
        return None


class ResolutionWatch:
    def __init__(self,session,decision):
        self.decision=decision
        self.parents={};self.paths=[];self.symlinks=False
        for root,entries in ((session.optimizer.source_root,decision.get('source_sha256',{})),
                             (session.optimizer.evidence_root,decision.get('evidence_sha256',{}))):
            for name in entries:
                lexical=root/name
                for parent in lexical.parents:
                    if parent not in self.parents:self.parents[parent]=metadata(parent)
                leaf=metadata(lexical)
                if leaf is not None and stat.S_ISLNK(leaf[2]):self.symlinks=True
                canonical=lexical.resolve()
                if canonical.is_relative_to(root):self.paths.append((lexical,canonical))
        self.symlinks |= any(m is not None and stat.S_ISLNK(m[2]) for m in self.parents.values())

    def unchanged_ancestors(self):
        if self.symlinks:return False
        if any(metadata(p)!=old for p,old in self.parents.items()):return False
        # A regular leaf can be replaced by a symlink without changing its target.
        # Check lstat rather than following that link through cached canonical paths.
        for lexical,_ in self.paths:
            m=metadata(lexical)
            if m is not None and stat.S_ISLNK(m[2]):return False
        return True

    def stamps(self):
        result={}
        for _,path in self.paths:
            try:
                s=path.stat();result[path]=(s.st_size,s.st_mtime_ns,s.st_ctime_ns)
            except FileNotFoundError:result[path]=None
        return result


class ResolvedInferenceSession(InferenceSession):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self._resolution=None
        self.watch_records=dict(calls=0,rebuilds=0,symlink_fallbacks=0,closed=False,
                                policy='cached-ancestors-v1')

    def _file_stamps(self,decision):
        self.watch_records['calls']+=1
        program=self._resolution
        if program is None or program.decision is not decision or not program.unchanged_ancestors():
            program=ResolutionWatch(self,decision);self._resolution=program
            self.watch_records['rebuilds']+=1
        if program.symlinks:
            self.watch_records['symlink_fallbacks']+=1
            return super()._file_stamps(decision)
        return program.stamps()

    def close(self):
        try:super().close()
        finally:
            self._resolution=None
            self.watch_records['closed']=True


class ResolvedInferenceOptimizer(QualifiedInferenceOptimizer):
    """Explicit host-executor variant; no global method patch or automatic promotion."""
    @contextmanager
    def session(self,reference,workload_provider,*,objective='balanced',allocated_budget_bytes=None):
        if objective not in ('speed','capacity','balanced'):raise ValueError('invalid objective')
        if not _DISPATCH_LOCK.acquire(blocking=False):
            raise RuntimeError('inference dispatch is owned by another session')
        session=ResolvedInferenceSession(self,reference,workload_provider,objective,allocated_budget_bytes)
        try:yield session
        finally:
            try:session.close()
            finally:_DISPATCH_LOCK.release()
