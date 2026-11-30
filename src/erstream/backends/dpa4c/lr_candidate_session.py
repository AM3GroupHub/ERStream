# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Explicit experimental lowering; never invents or registers production costs."""
from contextlib import contextmanager,ExitStack
from copy import deepcopy
import hashlib
import os

from .lr_inference_executor import _DISPATCH_LOCK,UnsupportedPlan
from . import file_identity


class CandidateSession:
    def __init__(self,backend,provider,recipe,source_sha256):
        self.backend=backend;self.provider=provider;self.recipe=deepcopy(recipe)
        self.sources=dict(source_sha256);self._active=ExitStack();self._key=None;self._stamps=None;self._folders=None;self._closed=False
        self.decision=dict(path='experimental',implementation=deepcopy(recipe),scope='Unmeasured candidate; no production cache admission')
        self.records=dict(calls=0,optimized_calls=0,reference_calls=0,replans=0,failures=0)

    def _source_stamps(self,*,verify=False):
        """Verify containment and content once; later calls compare stat identities.

        Verification hashes the resolved file between two equal stat identities
        and requires the unresolved path to name that same file. Each later call
        stats every source through its unresolved path and lstats every directory
        between the source root and the sources, so an edited or replaced file, a
        redirected symlink or a directory swapped for a link all change the
        recorded identities.
        """
        if not self.sources:raise UnsupportedPlan('candidate source identities required')
        root=self.backend.source_root
        result={}
        for name,sha in self.sources.items():
            path=root/name
            try:
                if verify:
                    resolved=path.resolve()
                    if not resolved.is_relative_to(root) or not resolved.is_file():raise UnsupportedPlan('missing or escaping candidate source: '+name)
                    before=file_identity.stamp(resolved)
                    if hashlib.sha256(resolved.read_bytes()).hexdigest()!=sha:raise UnsupportedPlan('candidate source identity changed: '+name)
                    if file_identity.stamp(resolved)!=before or file_identity.stamp(path)!=before:
                        raise UnsupportedPlan('candidate source identity changed during verification: '+name)
                result[name]=file_identity.stamp(path)
            except OSError:raise UnsupportedPlan('missing or escaping candidate source: '+name) from None
        if verify or self._folders is None:
            self._folders=sorted({os.fspath(parent) for name in self.sources for parent in (root/name).parents if parent.is_relative_to(root)})
        for folder in self._folders:
            try:info=os.lstat(folder)
            except OSError:raise UnsupportedPlan('candidate source directory changed: '+folder) from None
            result['dir:'+folder]=(info.st_mode,info.st_dev,info.st_ino)
        return result

    def __call__(self,positions):
        if self._closed:raise RuntimeError('candidate session is closed')
        key=self.provider(positions)
        if self._key is not None and key!=self._key:raise UnsupportedPlan('candidate workload changed during experiment')
        reason=self.backend.eligible(key,self.recipe)
        if reason:raise UnsupportedPlan(reason)
        if self._key is None:
            self._stamps=self._source_stamps(verify=True)
            self._active.enter_context(self.backend.activate(deepcopy(self.recipe)))
            self._key=key;self.records['replans']+=1
        elif self._source_stamps()!=self._stamps:raise UnsupportedPlan('candidate sources changed during experiment')
        self.records['calls']+=1;self.records['optimized_calls']+=1
        try:return self.backend.evaluator(positions)
        except BaseException:
            self.records['failures']+=1
            raise

    def close(self):
        if not self._closed:
            self._closed=True;self._active.close()


@contextmanager
def candidate_session(backend,provider,*,recipe,source_sha256):
    """Hold exclusive dispatch for a guarded candidate with no measured costs.

    A real provider supplies the preflight key on the first call and actual graph
    keys thereafter. Any input/source/eligibility drift rejects the experiment;
    errors propagate without reference retries. Raw failures must be retained by
    the isolated-process launcher. Production selection remains a separate API.
    """
    if not _DISPATCH_LOCK.acquire(blocking=False):raise RuntimeError('inference dispatch is owned by another session')
    session=CandidateSession(backend,provider,recipe,source_sha256)
    try:yield session
    finally:
        try:session.close()
        finally:_DISPATCH_LOCK.release()
