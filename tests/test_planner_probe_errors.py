# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Probe failures that are not capacity limits must surface."""
import pytest

from erstream.plan.resource import PlannerRefusal, ProbeOOM, choose


def _report(n=2):
    candidates = [dict(devices=1, score=i, estimated_peak_bytes=[1 + i], grid=(i + 1, 1, 1), feasible=True)
                  for i in range(n)]
    return dict(candidates=candidates, objective='latency', probe_timings=[])


def _measure(failures):
    def measure(candidate, warmups, calls):
        failure = failures.get(candidate['score'])
        if failure is not None:
            raise failure
        return [0.1 + 0.01 * candidate['score']] * 2
    return measure


def test_all_probes_crashing_raises_instead_of_falling_back():
    measure = _measure({0: TypeError('bad argument'), 1: TypeError('bad argument')})
    with pytest.raises(RuntimeError, match='failed with errors') as info:
        choose(_report(), planner='probe', measure=measure)
    assert isinstance(info.value.__cause__, TypeError)


def test_crash_beside_a_passing_probe_warns_and_records_it():
    with pytest.warns(RuntimeWarning, match='failed with errors'):
        report = choose(_report(), planner='probe', measure=_measure({0: TypeError('bad argument')}))
    assert report['choice']['score'] == 1
    assert any('failed with errors' in w for w in report['warnings'])
    assert report['probe_timings'][0]['failure_kind'] == 'error'


def test_all_probes_out_of_memory_still_raise_probe_oom():
    measure = _measure({0: RuntimeError('CUDA out of memory'), 1: RuntimeError('CUDA out of memory')})
    with pytest.raises(ProbeOOM):
        choose(_report(), planner='probe', measure=measure)


def test_refusals_fall_back_to_the_model_choice():
    measure = _measure({0: PlannerRefusal('grid refused'), 1: PlannerRefusal('grid refused')})
    with pytest.warns(RuntimeWarning, match='refused'):
        report = choose(_report(), planner='probe', measure=measure)
    assert report['probe_fallback'] is True
