# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Optional speed policies. Recompute capacity admission is never tightened."""


def calibrated(model):
    return bool(model and (model.get('profile') or model.get('probe_completed')))


def policies(candidate, total_memory, model):
    """The 80% rule is for optional speed features, not capacity admission."""
    peaks = candidate['estimated_peak_bytes']
    safe = calibrated(model) and all(p <= .8*m for p,m in zip(peaks,total_memory))
    # Bound every geometric bucket to 1.3x its legacy bucket. Use a deliberately
    # stronger whole-peak bound, including retained graphs and solver workspace.
    buckets = safe and all(1.3*p <= .8*m for p,m in zip(peaks,total_memory))
    return dict(within_speed_budget=safe,retain_admitted=safe and candidate.get('response','retain')=='retain', bucket_policy='geometric' if buckets else 'legacy',
                speed_headroom=.8, bucket_growth_bound=1.3)


def imbalance(loads):
    if not loads:
        return None
    mean = sum(loads)/len(loads)
    return dict(loads=list(loads),max_over_mean=max(loads)/mean if mean else 1.,
                relative_to_mean=[v/mean-1 if mean else 0. for v in loads])


def structural(metric):
    return float(metric['owners']+metric['nodes']+metric['edges']/32.)


def metric_costs(metrics):
    """Use observed tile sums where available, with a structural fallback scale."""
    known = [m for m in metrics if m.get('seconds',0.) > 0.]
    scale = sum(m['seconds'] for m in known)/sum(structural(m) for m in known) if known else 1.
    return [m.get('seconds',0.) or structural(m)*scale for m in metrics], 'observed tile time' if known else 'built nodes/edges'


def capacity_safe(groups, baseline, owners, nodes, edges, retain=False):
    """Do not increase baseline worst-rank resident ownership/retained graphs.

    The largest worker tile is invariant under permutation. Root has additional
    global buffers, so never move a larger tile/retained set onto rank 0.
    """
    def values(assignment, weights, reducer=sum):
        return [sum(weights[t] for t in g) if reducer is sum else max((weights[t] for t in g),default=0.) for g in assignment]
    for weights in (owners,):
        a,b=values(groups,weights),values(baseline,weights)
        if a[0]>b[0] or max(a)>max(b):
            return False
    for weights in (nodes,edges):
        a,b=values(groups,weights,max),values(baseline,weights,max)
        if a[0]>b[0]:
            return False
        # Candidate topology stays cached even in recompute mode. Guard its
        # resident node/edge sum as well as the retained activation set.
        a,b=values(groups,weights),values(baseline,weights)
        if a[0]>b[0] or max(a)>max(b):
            return False
    return True


def record_backend(ev):
    """Only scalar tile metadata crosses queues; no graphs or edge migration."""
    ts = ev._ts
    if ts is None or not ts.tiles:
        return
    if not (ev.bucket_policy=='geometric' or getattr(ev,'observe_tiles',False) or ev._rank_profile is not None or
            getattr(ev,'_balance_rebuild',-1)!=ev.rebuilds):
        return
    ev._balance_rebuild=ev.rebuilds
    info=ev.tile_info() if hasattr(ev,'tile_info') else {'rank0':ts.info()}
    metrics=[]; rank_times=[]; changes=[]; current=[]
    for rank in range(getattr(ev,'W',1)):
        value=info[f'rank{rank}']
        metrics.extend(dict(m,rank=rank) for m in value.get('tile_metrics',[]))
        rank_times.append(value.get('observed_tile_seconds',0.))
        changes.append(value.get('bucket_changes_step',0))
        current.append(value.get('timings_current',False))
    costs,source=metric_costs(metrics)
    ev.tile_cost_history={m['key']:dict(m,cost=c) for m,c in zip(metrics,costs)}
    ev.balance_observed=dict(source=source,timings_current=all(current), rank_time_imbalance=imbalance(rank_times) if any(rank_times) else None,
                             bucket_changes_per_rank=changes, tiles=metrics)
    if hasattr(ev,'plan_sink'):
        loads=[sum(c for m,c in zip(metrics,costs) if m['rank']==rank) for rank in range(getattr(ev,'W',1))]
        ev.plan_sink['predicted_imbalance']=getattr(ev,'balance_prediction',dict(source=source,imbalance=imbalance(loads)))
        ev.plan_sink['observed_imbalance']=ev.balance_observed
        ev.plan_sink['bucket_changes_per_rank']=changes


def warm_buckets(ev, backend, r, *, born=False):
    """Tune before sampling load, then tune/re-sample the admitted assignment.

    Four sequential calls on multiple ranks; a single rank needs only one.
    No second set of graphs or positions is resident for this schedule.
    """
    ev.next_born=born
    ev(r)
    calls=1
    if getattr(backend,'W',1)>1 and getattr(backend,'tile_cost_history',None):
        ev(r)  # Settled per-tile costs, not first-use compilation latency.
        backend._ref=None
        ev(r)  # Apply guarded LPT and tune each rank's new bucket shapes.
        ev(r)  # Settled costs for the new rank/bucket combinations.
        calls+=3
    return calls
