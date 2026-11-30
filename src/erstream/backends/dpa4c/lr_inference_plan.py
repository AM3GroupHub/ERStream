# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Exact-workload cache of qualified inference plans and measured Pareto costs.

This policy does not claim capacity admission from allocated-memory estimates.
Unknown workloads return a reference decision; a caller must separately ensure
that its reference evaluator supports the requested model and outputs.
"""
from dataclasses import asdict, dataclass
from copy import deepcopy
import hashlib
import json
from pathlib import Path


@dataclass(frozen=True)
class WorkloadKey:
    checkpoint_sha256: str
    structure_sha256: str
    physics_sha256: str
    runtime_sha256: str
    kernel_abi_sha256: str
    architecture: str
    nodes: int
    edge_slots: int
    pme_mesh: tuple[int, int, int]
    outputs: tuple[str, ...]
    graph_layout: str

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self),sort_keys=True,separators=(',',':')).encode()).hexdigest()


@dataclass(frozen=True)
class MeasuredPlan:
    name: str
    workload: WorkloadKey
    median_step_ms: float
    allocated_peak_bytes: int
    device_used_peak_sampled_bytes: int
    independent_processes: int
    fidelity_passed: bool
    source_sha256: dict[str,str]
    evidence_sha256: dict[str,str]
    implementation: dict[str,object]

    def validate(self) -> None:
        import math
        if not self.fidelity_passed or self.independent_processes < 3:
            raise ValueError('plan requires unchanged fidelity gates and three independent processes')
        if not math.isfinite(self.median_step_ms) or self.median_step_ms <= 0:
            raise ValueError('invalid step cost')
        if self.allocated_peak_bytes <= 0 or self.device_used_peak_sampled_bytes <= 0:
            raise ValueError('invalid memory cost')
        if not self.source_sha256 or not self.evidence_sha256:
            raise ValueError('source and evidence identities are required')
        hashes=[self.workload.checkpoint_sha256,self.workload.structure_sha256,self.workload.physics_sha256,
                self.workload.runtime_sha256,self.workload.kernel_abi_sha256,*self.source_sha256.values(),*self.evidence_sha256.values()]
        if any(not isinstance(h,str) or len(h)!=64 or any(c not in '0123456789abcdef' for c in h) for h in hashes):
            raise ValueError('invalid SHA256 identity')
        if self.workload.nodes<1 or self.workload.edge_slots<1 or len(self.workload.pme_mesh)!=3 or any(n<1 for n in self.workload.pme_mesh):
            raise ValueError('invalid workload shape')
        if not self.workload.outputs or len(set(self.workload.outputs))!=len(self.workload.outputs) or not set(self.workload.outputs)<={'energy','force','stress','charge','bec'}:
            raise ValueError('invalid output contract')


def pareto_frontier(plans: list[MeasuredPlan]) -> list[MeasuredPlan]:
    """Retain lower-memory/slower candidates; compare only one exact workload."""
    for p in plans:p.validate()
    if len({p.workload.digest() for p in plans})>1:raise ValueError('cannot compare different workloads')
    return sorted([p for p in plans if not any(
        q.median_step_ms<=p.median_step_ms and q.allocated_peak_bytes<=p.allocated_peak_bytes
        and (q.median_step_ms<p.median_step_ms or q.allocated_peak_bytes<p.allocated_peak_bytes)
        for q in plans)],key=lambda p:(p.median_step_ms,p.allocated_peak_bytes,p.name))


class InferencePlanCache:
    def __init__(self):self._plans={};self.revision=0

    def register(self,plan:MeasuredPlan) -> None:
        plan.validate();key=plan.workload.digest();bucket=self._plans.setdefault(key,{})
        bucket[plan.name]=deepcopy(plan);self.revision+=1

    def identity_paths(self,workload:WorkloadKey) -> dict:
        """Names to watch for source/evidence drift, including rejected plans."""
        plans=self._plans.get(workload.digest(),{}).values()
        return dict(source_sha256={name:digest for p in plans for name,digest in p.source_sha256.items()},
                    evidence_sha256={name:digest for p in plans for name,digest in p.evidence_sha256.items()})

    def select(self,workload:WorkloadKey,*,objective='balanced',allocated_budget_bytes=None,
               source_root:Path|None=None,evidence_root:Path|None=None) -> dict:
        if objective not in ('speed','capacity','balanced'):raise ValueError('invalid objective')
        plans=list(self._plans.get(workload.digest(),{}).values())
        if source_root is None or evidence_root is None:
            return dict(path='reference',reason='source and evidence roots required for cache verification')
        valid=[]
        for plan in plans:
            identities=[(source_root,plan.source_sha256),(evidence_root,plan.evidence_sha256)]
            good=True
            for root,entries in identities:
                for name,digest in entries.items():
                    path=(root/name).resolve()
                    if not path.is_relative_to(root.resolve()) or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
                        good=False;break
                if not good:break
            if good:valid.append(plan)
        frontier=pareto_frontier(valid)
        feasible=[p for p in frontier if allocated_budget_bytes is None or p.allocated_peak_bytes<=allocated_budget_bytes]
        if not feasible:return dict(path='reference',reason='no qualified, source-valid plan within measured allocation budget',frontier=[p.name for p in frontier])
        selected=min(feasible,key=(lambda p:(p.allocated_peak_bytes,p.median_step_ms,p.name)) if objective=='capacity' else (lambda p:(p.median_step_ms,p.allocated_peak_bytes,p.name)))
        return dict(path='optimized',plan=selected.name,implementation=deepcopy(selected.implementation),
            workload_sha256=workload.digest(),frontier=[p.name for p in frontier],objective=objective,
            source_sha256=deepcopy(selected.source_sha256),evidence_sha256=deepcopy(selected.evidence_sha256),
            median_step_ms=selected.median_step_ms,allocated_peak_bytes=selected.allocated_peak_bytes,
            scope='Exact qualified workload only; allocation budget is not total-device OOM admission or proven maximum capacity')

    def save(self,path:Path) -> None:
        data=dict(schema=1,plans=[asdict(p) for key in sorted(self._plans) for p in self._plans[key].values()])
        temporary=path.with_suffix(path.suffix+'.tmp');temporary.write_text(json.dumps(data,indent=2)+'\n');temporary.replace(path)

    @classmethod
    def load(cls,path:Path):
        data=json.loads(path.read_text())
        if data['schema']!=1:raise ValueError('unsupported cache schema')
        result=cls()
        for row in data['plans']:
            key=row.pop('workload');key['pme_mesh']=tuple(key['pme_mesh']);key['outputs']=tuple(key['outputs'])
            result.register(MeasuredPlan(workload=WorkloadKey(**key),**row))
        return result
