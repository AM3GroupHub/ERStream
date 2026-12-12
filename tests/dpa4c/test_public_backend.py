# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Common evaluator/CLI contract with CPU tensors and fake native sessions."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json
import sys

import numpy as np
import pytest
import torch
from ase import Atoms

from erstream.backends.dpa4c import backend
from erstream.backends.dpa4c.evaluator import DPA4CEvaluator
from erstream.backends.session import hook_ownership
from erstream.evaluator import build_evaluator
from erstream.cli import read_config, validate_family_modes, gate_dpa
from erstream.models import ModelSpec


def checkpoint(tmp_path, family='dpa4c'):
    assert family == 'dpa4c'
    path=tmp_path/'model.pt'
    torch.save({'model': {'_extra_state': {'model_params': {
        'type':'dp_lr','descriptor':{'type':'dpa4c'},'long_range':{'charge_net':{}}}}}},path)
    return path


@pytest.fixture
def atoms():
    return Atoms('H2',positions=[[1,1,1],[2,1,1]],cell=[12]*3,pbc=True)


class FakeBackend:
    def __init__(self, atoms, execution='optimized'):
        self.execution=execution;self.charge_spin=(0.,1.)
        self.plan={'model_family':'dpa4c','execution':execution}
        self.model=torch.nn.Linear(1,1).double()
        self.model.get_type_map=lambda:['H']
        self.force=torch.zeros((len(atoms),3),dtype=torch.float64)
        self.born=torch.arange(len(atoms)*9,dtype=torch.float64).reshape(-1,3,3)
        self.virial=torch.arange(9,dtype=torch.float64).reshape(3,3)
        self.ev=self.evaluator=SimpleNamespace(model=self.model,home=torch.device('cpu'),atype=np.zeros(len(atoms),dtype=int),
            eps_inf=4.,charge_spin=self.charge_spin,rebuilds=2,results={},compute_born=True,
            set_compute_virial=lambda value:None)
        self.calls=0;self.closed=False;self.error=None;self.reuse_born=False;self.poison=None
    def __call__(self, positions):
        self.calls+=1
        if self.error:raise self.error
        self.force.fill_(self.calls)
        # Real sessions publish fresh result tensors per call; the force buffer is stable.
        if self.reuse_born:self.born.add_(1)
        else:self.born=self.born+1
        self.virial.add_(1)
        self.ev.results=dict(force=self.force,charge=torch.tensor([2.,-2.]),raw_charge=torch.tensor([3.,1.]),
            dE_dq=torch.tensor([0.2,-0.2]),born_charge=self.born,virial=self.virial)
        if self.poison:
            (self.force if self.poison=='force' else self.ev.results[self.poison]).view(-1)[0]=float('nan')
        return float(self.calls),self.force
    def set_total_charge(self, value):
        if float(value) != self.charge_spin[0]:
            raise ValueError('DPA optimized total_charge cannot change: native runtime identity pins charge_spin')
    def close(self):self.closed=True


def evaluator(atoms,execution='optimized',**kwargs):
    b=FakeBackend(atoms,execution)
    return DPA4CEvaluator(b,atoms,**kwargs),b


def test_stable_device_buffer_and_independent_nine_component_snapshots(atoms):
    ev,b=evaluator(atoms,compute_born=True,compute_virial=True)
    pointer=ev.forces.data_ptr();positions=torch.tensor(atoms.positions)
    energy,forces=ev(positions)
    assert energy==1 and forces is ev.forces and forces.data_ptr()==pointer
    snapshot=ev.results;first_born=snapshot['born'].copy();first_force=snapshot['force'].copy()
    assert first_born.shape==(2,3,3)
    np.testing.assert_equal(snapshot['born_charge'],first_born)
    np.testing.assert_equal(snapshot['raw_charge'],[3.,1.])
    np.testing.assert_equal(snapshot['charge'],[2.,-2.])
    np.testing.assert_equal(ev.stress,-ev.virial/np.linalg.det(atoms.cell.array))
    first_virial=ev.virial.copy();device_virial=ev.virial_dev.clone()
    ev(positions+0.1)
    np.testing.assert_equal(snapshot['force'],first_force)
    np.testing.assert_equal(snapshot['born'],first_born)
    assert ev.calls==2 and ev.rebuilds==2 and ev.forces.data_ptr()==pointer
    assert not np.array_equal(ev.virial,first_virial)
    assert not torch.equal(ev.virial_dev,device_virial)
    ev.positions.zero_();np.testing.assert_allclose(ev.positions,positions+0.1)
    copy=ev.masses();copy.fill(0);assert ev.masses().sum()>0
    ev.close();ev.close();assert b.closed


def test_snapshots_alias_fresh_outputs_without_copies(atoms,monkeypatch):
    monkeypatch.setattr('erstream.backends.dpa4c.evaluator.SNAPSHOT_COPY_ELEMENTS',1)   # treat the toy arrays as per-atom
    ev,b=evaluator(atoms,compute_born=True)
    ev(torch.tensor(atoms.positions))
    born=dict.__getitem__(ev.results,'born')
    # Held by reference (no per-atom copy); born and born_charge share one tensor.
    assert born.data_ptr()==dict.__getitem__(ev.results,'born_charge').data_ptr()==b.born.data_ptr()
    # The published force is a per-call copy, never the stable integrator buffer.
    assert dict.__getitem__(ev.results,'force').data_ptr()!=ev.forces.data_ptr()
    ev.close()


def test_in_place_reuse_of_a_retained_result_is_refused(atoms,monkeypatch):
    monkeypatch.setattr('erstream.backends.dpa4c.evaluator.SNAPSHOT_COPY_ELEMENTS',1)
    ev,b=evaluator(atoms,compute_born=True)
    positions=torch.tensor(atoms.positions)
    ev(positions);kept=ev.results;first=dict.__getitem__(kept,'born').clone()
    ev(positions)   # fresh outputs: the retained snapshot is untouched
    assert torch.equal(dict.__getitem__(kept,'born'),first)
    ev.clear_results()   # clearing must not drop tracking of caller-held snapshots
    b.born=dict.__getitem__(kept,'born');b.reuse_born=True   # recycle a two-call-old buffer
    with pytest.raises(RuntimeError,match='reused a published result buffer'):
        ev(positions)
    assert b.closed and not ev.results
    del kept
    ev2,b2=evaluator(atoms,compute_born=True)
    ev2(positions);b2.reuse_born=True
    ev2(positions)   # nobody retained the previous snapshot: reuse is harmless
    ev2.close()


def test_all_finite_bounds_temporaries_for_strided_inputs():
    from erstream.backends.dpa4c.evaluator import all_finite
    x=torch.zeros((40,6),dtype=torch.float64)[:,::2]
    assert not x.is_contiguous() and all_finite(x,chunk=7)
    x[33,1]=float('nan');assert not all_finite(x,chunk=7)
    y=torch.zeros(50,dtype=torch.float64);y[49]=float('inf');assert not all_finite(y,chunk=8)


@pytest.mark.parametrize('bad',[None,'force','charge','raw_charge','dE_dq','born_charge'])
def test_outputs_are_checked_with_one_sync_and_failures_are_named(atoms,monkeypatch,bad):
    from erstream.backends.dpa4c import evaluator as module
    calls=[]
    real=module.all_finite
    monkeypatch.setattr(module,'all_finite',lambda *t,**k:calls.append(len(t)) or real(*t,**k))
    ev,b=evaluator(atoms,compute_born=True)
    b.poison=bad
    positions=torch.tensor(atoms.positions)
    if bad is None:
        ev(positions)
        assert calls==[1,5] and ev.rebuilds==2   # positions, then force + four responses at once
        return
    message='non-finite or invalid DPA output' if bad=='force' else 'non-finite DPA response: '+bad
    with pytest.raises(FloatingPointError,match=message):ev(positions)
    assert b.closed


def test_rebuilds_reports_the_plugin_counter(atoms):
    ev,b=evaluator(atoms)
    del b.ev.rebuilds
    b.ev.rebuild_count=7
    assert ev.rebuilds==7


def test_backend_force_buffer_is_shared(atoms):
    ev,b=evaluator(atoms)
    assert ev.forces is not b.force   # the fake exposes no evaluator.forces
    b2=FakeBackend(atoms);b2.ev.forces=b2.force
    ev2=DPA4CEvaluator(b2,atoms)
    assert ev2.forces is b2.force
    energy,forces=ev2(torch.tensor(atoms.positions))
    assert forces is b2.force and torch.equal(forces,torch.ones_like(forces))
    ev.close();ev2.close()


@pytest.mark.parametrize('execution',['reference','optimized'])
def test_response_toggles_clear_stale_results(atoms,execution):
    ev,b=evaluator(atoms,execution=execution)
    ev.next_born=True;ev.set_compute_virial(True);ev(torch.tensor(atoms.positions))
    assert not ev.next_born and 'born' in ev.results and ev.stress is not None
    ev.set_compute_virial(False);ev(torch.tensor(atoms.positions))
    assert 'born' not in ev.results and 'born_charge' not in ev.results and ev.stress is None
    assert b.ev.compute_born is (execution=='optimized')
    ev.clear_results();assert not ev.results and torch.isnan(ev.forces).all()
    ev.close()


@pytest.mark.parametrize('change',['cell','field','screening','charge','force-buffer','positions','backend','pbc','atype','head'])
def test_invalidation_is_fail_closed_and_cleans_up(atoms,change):
    ev,b=evaluator(atoms,compute_born=True)
    positions=torch.tensor(atoms.positions)
    if change=='cell':ev.cell*=2
    elif change=='field':ev.efield=[0,0,float('nan')]
    elif change=='screening':ev.eps_inf=1
    elif change=='charge':b.ev.charge_spin=(1.,1.)
    elif change=='force-buffer':ev.forces=ev.forces.clone()
    elif change=='positions':positions.fill_(float('nan'))
    elif change=='pbc':ev.pbc=(True,True,False)
    elif change=='atype':ev.atype[0]=1
    elif change=='head':ev.head='other'
    else:b.error=RuntimeError('source or workload changed')
    with pytest.raises((ValueError,RuntimeError)):
        ev(positions)
    assert b.closed and not ev.results and torch.isnan(ev.forces).all()
    with pytest.raises(RuntimeError,match='closed'):ev(positions)
    assert b.calls<=1


def test_unchanged_cell_hvp_and_charge_contract(atoms):
    ev,b=evaluator(atoms)
    ev.set_cell(atoms.cell.array);ev.set_cell_device(torch.tensor(atoms.cell.array))
    with pytest.raises(ValueError,match='fixed cell'):ev.set_cell(atoms.cell.array*1.01)
    with pytest.raises(ValueError,match='cannot change'):ev.total_charge=1
    with pytest.raises(ValueError,match='unsupported'):ev.hessian_vector_product(torch.zeros(2,3))
    assert ev.cell_version==0 and not b.closed
    ev.close()


@pytest.mark.parametrize('key,value',[('cueq',False),('tiles',0),('response','auto'),('pair_schedule','x'),
    ('kernels',{}),('topology_backend','auto'),('memory_model',{}),('solver_kwargs',{})])
def test_mace_only_options_rejected_before_cuda(atoms,key,value,monkeypatch):
    monkeypatch.setattr(torch.cuda,'is_available',lambda:pytest.fail('CUDA probed'))
    with pytest.raises(ValueError,match='MACE-only'):
        backend.validate_options({key:value,'dpa4c':{'execution':'reference'}},atoms=atoms)


@pytest.mark.parametrize('mode',['npt','nph','relax-cell','hvp'])
def test_variable_cell_modes_refuse_before_build(atoms,mode):
    cfg=dict(model='unused',evaluator=dict(model_family='dpa4c',dpa4c=dict(execution='reference')),run=dict(mode=mode))
    with pytest.raises(ValueError,match='does not support'):
        validate_family_modes(cfg,atoms)


@pytest.mark.parametrize('devices',[['cpu'],[1],[]])
def test_multiple_or_wrong_devices_refused(atoms,devices):
    with pytest.raises(ValueError,match='one selected'):
        backend.validate_options(dict(devices=devices,dpa4c=dict(execution='reference')),atoms=atoms)


def test_bad_boundary_filter_unknown_option_and_environment(atoms,monkeypatch):
    opts=dict(dpa4c=dict(execution='reference'))
    atoms.pbc=[True,True,False]
    with pytest.raises(ValueError,match='fully periodic'):backend.validate_options(opts,atoms=atoms)
    with pytest.raises(ValueError,match='unknown nested'):backend.validate_options(dict(dpa4c=dict(execution='reference',charge_filter='x')))
    with pytest.raises(ValueError,match='native_artifact'):backend.validate_options({})
    monkeypatch.setenv('STO_PLAN_INDEX32','0')
    with pytest.raises(ValueError,match='environment'):backend.validate_options(opts)


def test_cross_family_session_ownership_and_exception_restoration():
    with hook_ownership('dpa4c'):
        for family in ('mace','dpa4c'):
            with pytest.raises(RuntimeError,match='owned'):
                with hook_ownership(family):pytest.fail('concurrent hooks')
    with pytest.raises(RuntimeError,match='injected'):
        with hook_ownership('mace'):
            with hook_ownership('mace'):raise RuntimeError('injected')
    with hook_ownership('dpa4c'):pass


def test_factory_auto_and_explicit_dispatch_never_enter_mace(tmp_path,atoms,monkeypatch):
    import erstream.evaluator as factory
    path=checkpoint(tmp_path,'dpa4c')
    monkeypatch.setattr(factory,'_build_mace_evaluator',lambda *a,**k:pytest.fail('MACE dispatch'))
    seen=[]
    def create(path,atoms,**kwargs):seen.append(kwargs);return evaluator(atoms)[0]
    monkeypatch.setattr(backend,'create_evaluator',create)
    for family in ('auto','dpa4c'):
        ev=build_evaluator(path,atoms,model_family=family,dpa4c={'execution':'reference'})
        ev.close()
    assert len(seen)==2 and all(k['dpa4c']['execution']=='reference' for k in seen)


def test_model_spec_loader_dpa_metadata_and_no_mace_keywords(tmp_path,monkeypatch):
    path=checkpoint(tmp_path,'dpa4c')
    calls=[]
    def load(path,**kwargs):calls.append(kwargs);return 'DPA',{'precision':'mixed'}
    monkeypatch.setattr(backend,'load_model',load)
    spec=ModelSpec(str(path),family='auto',backend_options={'execution':'reference'})
    assert spec.load('cpu')==('DPA',{'precision':'mixed','model_family':'dpa4c'})
    assert calls[0]['cueq'] is None and calls[0]['backend_options']=={'execution':'reference'}


def test_raw_charge_observer_leaves_physics_and_restores_after_exception(monkeypatch):
    raw=torch.tensor([3.,1.]);value={'charge':torch.tensor([1.,-1.])}
    def original(*args,**kwargs):return dict(value)
    driver=SimpleNamespace(_long_range_global=original)
    monkeypatch.setitem(sys.modules,'deepmd_lr.nvalchemi',SimpleNamespace(driver=driver))
    with pytest.raises(RuntimeError,match='injected'):
        with backend.raw_charge_observer():
            result=driver._long_range_global(None,None,None,raw)
            assert result['raw_charge'].data_ptr()==raw.data_ptr()
            torch.testing.assert_close(result['charge'],value['charge'])
            raise RuntimeError('injected')
    assert driver._long_range_global is original


@pytest.mark.parametrize('precision',['highest','high','medium'])
def test_open_failure_unwinds_math_and_process_owner(tmp_path,atoms,monkeypatch,precision,request):
    old=(torch.get_float32_matmul_precision(),torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32)
    def reset_math():
        torch.backends.cuda.matmul.allow_tf32=old[1]
        torch.backends.cudnn.allow_tf32=old[2]
        torch.set_float32_matmul_precision(old[0])
    request.addfinalizer(reset_math)
    torch.set_float32_matmul_precision(precision)
    opts=dict(dpa4c=dict(execution='reference'))
    monkeypatch.setattr(backend,'describe_plan',lambda *a,**k:{})
    monkeypatch.setattr(backend,'require_installed',lambda *a:None)
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False)
    before=(torch.get_float32_matmul_precision(),torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32)
    b=backend.DPABackend(opts)
    with pytest.raises(RuntimeError,match='exactly one visible'):b.open(tmp_path/'unused',atoms)
    assert before==(torch.get_float32_matmul_precision(),torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32)
    with pytest.raises(RuntimeError,match='cannot be reopened'):b.open(tmp_path/'unused',atoms)
    with hook_ownership('mace'):pass


def test_provider_reports_unknown_peak_and_never_mace_coefficients(tmp_path,atoms,monkeypatch):
    from erstream.plan.backend import provider_for
    path=checkpoint(tmp_path,'dpa4c')
    monkeypatch.setattr(backend,'load_model',lambda *a,**k:(object(),dict(cutoff=3.,type_map=['H'])))
    cfg=dict(model=str(path),evaluator=dict(model_family='dpa4c',dpa4c=dict(execution='reference',cell_bin_profile='b200')),run={})
    report=provider_for('dpa4c').plan(cfg,atoms)
    assert report['model_family']=='dpa4c' and report['memory']['peak_concurrent_bytes'] is None
    assert report['memory']['cell_grid']['requested_max_nbins']==33554432
    assert 'halo' not in json.dumps(report)
    modified=deepcopy(cfg);modified['evaluator']['dpa4c']['cell_bin_profile']='rtx5090'
    assert provider_for('dpa4c').plan(modified,atoms)['cache_key']!=report['cache_key']


def test_config_paths_and_unsupported_stages(tmp_path):
    path=tmp_path/'config.yaml'
    path.write_text('model: model.pt\ninput: atoms.xyz\nevaluator:\n  model_family: dpa4c\n  dpa4c: {execution: reference, workspace: work}\nrun: {mode: nve}\n')
    cfg=read_config(path)
    assert cfg['evaluator']['dpa4c']['workspace']==str(tmp_path/'work')
    path.write_text(path.read_text()+'stages: [{name: invalid, mode: npt}]\n')
    with pytest.raises(ValueError,match='does not support'):read_config(path)


def test_cli_gate_runs_reference_then_optimized_and_copies_five_outputs(atoms,monkeypatch):
    import erstream.cli as cli
    opened=[]
    def factory(path,atoms,**opts):
        ev,b=evaluator(atoms,opts['dpa4c']['execution'],compute_born=True,compute_virial=True)
        opened.append(b)
        assert all(old.closed for old in opened[:-1])
        return ev
    monkeypatch.setattr(cli,'build_evaluator',factory)
    cfg=dict(model='unused',evaluator={'dpa4c':{}})
    report=gate_dpa(cfg,atoms,1)
    assert report['status']=='PASS' and set(report['maxima'])=={'energy','force','stress','charge','born_charge'}
    assert all(b.closed for b in opened)


def test_small_cpu_integrator_keeps_force_view_live(atoms):
    ev,b=evaluator(atoms)
    r=torch.tensor(atoms.positions);velocity=torch.zeros_like(r)
    force_view=ev.forces
    for step in range(3):
        ev(r);velocity.add_(force_view*0.001);r.add_(velocity*0.001)
        assert force_view.data_ptr()==ev.forces.data_ptr()
    assert velocity.abs().sum()>0 and ev.calls==3
    # Validate the actual shared integrator checks when the MACE package is available.
    import importlib.util
    if importlib.util.find_spec('mace_er') is not None:
        from mace_er.nvalchemi.md import _check_atoms,_check_evaluator
        _check_evaluator(ev);_check_atoms(ev,atoms)
    ev.close();assert b.closed


def test_private_dpa_dispatch_and_mace_ownership_are_mutually_exclusive():
    from erstream.backends.dpa4c.lr_inference_executor import _DISPATCH_LOCK
    with hook_ownership('mace'):
        assert not _DISPATCH_LOCK.acquire(blocking=False)
    assert _DISPATCH_LOCK.acquire(blocking=False)
    try:
        for family in ('mace','dpa4c'):
            with pytest.raises(RuntimeError,match='owned'):
                with hook_ownership(family):pytest.fail('concurrent hooks')
    finally:
        _DISPATCH_LOCK.release()
    with hook_ownership('dpa4c'):
        assert _DISPATCH_LOCK.acquire(blocking=False)
        _DISPATCH_LOCK.release()


@pytest.mark.parametrize('failure',[None,'evaluation','optimized-entry'])
def test_real_backend_stack_with_cpu_plugin_doubles(atoms,tmp_path,monkeypatch,failure):
    import importlib
    from contextlib import contextmanager
    from erstream.runtime import configure_caches
    assert callable(configure_caches)
    flags=[]
    model=torch.nn.Linear(1,1).double();model.get_type_map=lambda:['H']
    monkeypatch.setattr(model,'to',lambda *a,**k:model)
    class Upstream:
        home=torch.device('cpu');atype=np.zeros(2,dtype=int);eps_inf=1.;charge_spin=(0.,1.);rebuilds=0
        cell=atoms.cell.array.copy()
        _partitions=[object()];_replicas={'cpu':model};_reference_positions=object()
        def __init__(self):self.model=model;self.results={};self.calls=0
        def set_compute_virial(self,flag):self.compute_virial=flag
        def __call__(self,r):
            self.calls+=1
            if failure=='evaluation':raise RuntimeError('injected evaluation')
            self.results=driver._long_range_global(None,None,None,torch.tensor([3.,1.]))
            self.results.update(born_charge=torch.arange(18.,dtype=torch.float64).reshape(2,3,3),virial=torch.eye(3))
            return 2.,torch.ones_like(r)
    upstream=Upstream()
    def original(*a,**k):return {'charge':torch.tensor([1.,-1.]),'dE_dq':torch.zeros(2)}
    driver=SimpleNamespace(_long_range_global=original)
    @contextmanager
    def compiled(model):
        flags.append('enter')
        try:yield
        finally:flags.append('exit')
    monkeypatch.setitem(sys.modules,'deepmd_lr.nvalchemi',SimpleNamespace(driver=driver))
    monkeypatch.setitem(sys.modules,'deepmd_lr.nvalchemi.setup',SimpleNamespace(build_evaluator=lambda *a,**k:upstream))
    monkeypatch.setitem(sys.modules,'deepmd_lr.nvalchemi.bec_schedule',SimpleNamespace(compiled_bec_inference=compiled))
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True)
    monkeypatch.setattr(torch.cuda,'device_count',lambda:1)
    monkeypatch.setattr(importlib.import_module('erstream.runtime'),'configure_caches',lambda *a:None)
    monkeypatch.setattr(backend,'load_model',lambda *a,**k:(model,dict(precision_policy={},toolkit_source_identity='a'*64)))
    monkeypatch.setattr(backend,'describe_plan',lambda *a,**k:dict(cache_key='a'*64))
    monkeypatch.setattr(backend,'require_installed',lambda *a:None)
    options=dict(compute_born=True,compute_virial=True,dpa4c=dict(execution='reference'))
    if failure=='optimized-entry':
        options['dpa4c'].update(execution='optimized',hardware_profile='b200',native_artifact=str(tmp_path))
        monkeypatch.setattr(backend,'load_native_once',lambda *a,**k:None)
        monkeypatch.setattr(backend,'stage_artifact',lambda root,source:source)
        work=tmp_path/'work';work.mkdir()
        monkeypatch.setattr(backend.resources,'prepare_workspace',lambda *a,**k:work)
        monkeypatch.setattr(backend,'plugin_identity',lambda:(tmp_path,{}))
        pipeline=importlib.import_module('erstream.backends.dpa4c.lr_pipeline_compiler')
        def compile_empty(*a,**k):
            assert k['config'].toolkit_ops=='0.6.0'
            return SimpleNamespace(strategies=[],manifest={},source_root=work)
        monkeypatch.setattr(pipeline,'compile_inference_pipeline',compile_empty)
        capacity=importlib.import_module('erstream.backends.dpa4c.lr_pipeline_capacity_catalog')
        class Provider:
            architecture='10.0'
            def __init__(self,*a,**k):self.runtime_static={}
        monkeypatch.setattr(capacity,'PipelineEvaluatorRuntimeKey',Provider)
        modules=[('lr_pipeline_capacity_catalog','compile_capacity_variants'),('lr_pme_force_buffer_backend','compile_pme_force_buffers'),
            ('lr_identity_strain_backend','compile_identity_strain'),('lr_pme_unit_gradient_backend','compile_unit_pme_gradients'),
            ('lr_charge_mask_cache_backend','compile_charge_mask_cache'),('lr_single_system_pme_backend','compile_single_system_pme'),
            ('lr_byte_image_packets_backend','compile_byte_image_packets'),('lr_pme_force_flow_backend','compile_pme_force_flow'),
            ('lr_fft_shared_workspace_backend','compile_shared_fft_workspace')]
        for module,name in modules:
            monkeypatch.setattr(importlib.import_module('erstream.backends.dpa4c.'+module),name,lambda p,**k:p)
    import os
    before=dict(os.environ)
    if failure=='optimized-entry':
        with pytest.raises(RuntimeError,match='no supported native'):
            backend.create_evaluator(tmp_path/'unused',atoms,**options)
        assert upstream.calls==0 and flags==['enter','exit']
    else:
        ev=backend.create_evaluator(tmp_path/'unused',atoms,**options)
        if failure=='evaluation':
            with pytest.raises(RuntimeError,match='injected evaluation'):ev(torch.tensor(atoms.positions))
        else:
            energy,force=ev(torch.tensor(atoms.positions));assert energy==2. and force.data_ptr()==ev.forces.data_ptr()
            np.testing.assert_equal(ev.results['raw_charge'],[3.,1.])
        ev.close()
        assert not flags  # Explicit reference leaves compiled BEC hooks untouched.
    assert driver._long_range_global is original
    assert upstream._partitions is None and not upstream._replicas
    assert before==dict(os.environ)
    with hook_ownership('mace'):pass


@pytest.mark.parametrize('close_failure',[False,True])
def test_cli_fake_integrator_runs_fixed_cell_and_one_shot_born(atoms,tmp_path,monkeypatch,close_failure):
    import erstream.cli as cli
    ev,b=evaluator(atoms)
    class Integrator:
        closed=False
        def __init__(self,ev,atoms,*a,**k):
            self.ev=ev;self.nsteps=0;self.observers=[]
            self.thermo=SimpleNamespace(temperature=300.,potential_energy=0.,kinetic_energy=0.)
        def attach(self,fn,interval,**kwargs):self.observers.append((fn,interval))
        def stop(self):pass
        def save_checkpoint(self):pass
        def run(self,steps):
            force_view=self.ev.forces
            for _ in range(steps):
                self.thermo.potential_energy,_=self.ev(torch.tensor(atoms.positions))
                assert force_view.data_ptr()==self.ev.forces.data_ptr()
                self.nsteps+=1
                for function,interval in self.observers:
                    if self.nsteps%interval==0:function()
        def close(self):
            Integrator.closed=True
            if close_failure:raise RuntimeError('injected integrator close')
    md=SimpleNamespace(**{name:Integrator for name in ('Langevin','NoseHooverChainNVT','VelocityVerlet','MTKNPT','MTKNPH')})
    monkeypatch.setitem(sys.modules,'deepmd_lr.nvalchemi.md',md)
    monkeypatch.setitem(sys.modules,'deepmd_lr.nvalchemi.optimize',SimpleNamespace(FIRE2=Integrator))
    monkeypatch.setattr(cli,'build_evaluator',lambda *a,**k:ev)
    monkeypatch.setattr(cli,'atomic_checkpoints',lambda *a:None)
    monkeypatch.setattr(cli,'save_final',lambda *a,**k:None)
    cfg=dict(model='unused',output=str(tmp_path),evaluator=dict(model_family='dpa4c',dpa4c=dict(execution='reference')),
        run=dict(mode='nve',steps=3,born_every=2,initialize_velocities=False,log_every=1))
    if close_failure:
        with pytest.raises(RuntimeError,match='integrator close'):cli.run(cfg,atoms,{})
    else:
        assert cli.run(cfg,atoms,{})==0
    assert ev.calls==3 and b.closed and Integrator.closed
    assert [p.name for p in tmp_path.glob('born-*.npy')]==['born-000000002.npy']
    assert np.load(tmp_path/'born-000000002.npy').shape==(2,3,3)
    assert json.loads((tmp_path/'plan.json').read_text())['model_family']=='dpa4c'


def test_ase_common_units_aliases_and_closed_failure(atoms,monkeypatch):
    import erstream.ase as module
    ev,b=evaluator(atoms,compute_virial=True)
    monkeypatch.setattr(module,'build_evaluator',lambda *a,**k:ev)
    calc=module.ERStreamCalculator('unused',model_family='dpa4c',dpa4c=dict(execution='reference'))
    calc.calculate(atoms,['forces','stress','born'])
    snapshot=calc.results
    assert snapshot['born'].shape==(2,9) and snapshot['forces'].shape==(2,3)
    assert snapshot['stress'].shape==(6,)
    old=snapshot['born'].copy()
    calc.calculate(atoms,['forces','born'])
    np.testing.assert_equal(snapshot['born'],old)
    b.error=RuntimeError('injected evaluation')
    with pytest.raises(RuntimeError,match='injected'):calc.calculate(atoms,['forces'])
    assert b.closed and calc.evaluator is None


def test_dpa_mace_hook_rejection_is_atomic_across_threads():
    from threading import Thread
    from erstream.backends.dpa4c.lr_inference_executor import _DISPATCH_LOCK
    errors=[]
    with hook_ownership('dpa4c'):
        def other():
            assert not _DISPATCH_LOCK.acquire(blocking=False)
            try:
                with hook_ownership('mace'):errors.append('incorrectly entered')
            except RuntimeError:errors.append('refused')
        thread=Thread(target=other);thread.start();thread.join(timeout=5)
        assert not thread.is_alive()
    assert errors==['refused']


def test_unknown_toolkit_and_ase_hvp_refuse_without_cuda(atoms,tmp_path,monkeypatch):
    monkeypatch.setattr(torch.cuda,'is_available',lambda:pytest.fail('CUDA probed'))
    monkeypatch.setattr(backend,'describe_plan',lambda *a,**k:{})
    def refuse(*a):raise ValueError('unknown Toolkit-Ops producer source')
    monkeypatch.setattr(backend,'require_installed',refuse)
    b=backend.DPABackend(dict(dpa4c=dict(execution='reference')))
    with pytest.raises(ValueError,match='unknown Toolkit-Ops'):b.open(tmp_path/'unused',atoms)
    with hook_ownership('mace'):pass
    from erstream.ase import ERStreamCalculator
    calc=ERStreamCalculator('unused',model_family='dpa4c',dpa4c=dict(execution='reference'))
    with pytest.raises(ValueError,match='unsupported'):calc.hessian_vector_product(torch.zeros(2,3),atoms)
    assert calc.evaluator is None


def test_fresh_artifact_snapshot_is_contained_and_rechecked_without_loading(tmp_path,monkeypatch):
    from .toolchains import toolchain
    root=Path(__file__).resolve().parents[2]
    data=tmp_path/'data';backend.resources.generate_resources(root,data)
    original=backend.build.prepare_native('sto','readout','b200',toolchain(),resources=data,cache=tmp_path/'build-cache')
    receipt=json.loads((original/'build.json').read_text())
    (original/'library.so').write_bytes(b'CPU-only synthetic fresh receipt; never a loadable library')
    (original/'build.log').write_text('synthetic; no compiler invoked\n')
    (original/'binary-inspection.txt').write_text('synthetic sm_100\n')
    receipt.update(status='built',library='library.so',library_sha256=backend.sha256(original/'library.so'),
        binary_architectures=['sm_100'],build_log_sha256=backend.sha256(original/'build.log'),
        binary_inspection_sha256=backend.sha256(original/'binary-inspection.txt'),executed_commands=receipt['commands'],native_abi={
            'native_tile_limit':32768,'namespace':receipt['inputs']['abi']['namespace']})
    (original/'build.json').write_text(json.dumps(receipt))
    workspace=tmp_path/'workspace';workspace.mkdir()
    monkeypatch.setattr(torch.ops,'load_library',lambda *a:pytest.fail('native library loaded on CPU'))
    staged=backend.stage_artifact(workspace,original)
    assert staged.is_relative_to(workspace) and staged.name==receipt['build_key']
    assert backend.stage_artifact(workspace,original)==staged
    assert backend.sha256(staged/'library.so')==receipt['library_sha256']
    (staged/'library.so').write_bytes(b'modified')
    with pytest.raises(ValueError,match='changed'):backend.stage_artifact(workspace,original)


def test_native_namespace_reuse_refuses_a_different_binary(monkeypatch,tmp_path):
    monkeypatch.setattr(backend,'_LOADED_NATIVE',{})
    record=dict(namespace='synthetic',library_sha256='a'*64)
    monkeypatch.setattr(backend.build,'read_native_record',lambda *a:dict(record))
    loaded=[]
    def load(*a,**k):loaded.append(True);return dict(record,profile='b200')
    monkeypatch.setattr(backend.build,'load_native',load)
    backend.load_native_once(tmp_path,profile='b200')
    backend.load_native_once(tmp_path,profile='b200')
    assert len(loaded)==1
    record['library_sha256']='b'*64
    with pytest.raises(ValueError,match='different binary'):backend.load_native_once(tmp_path,profile='b200')


@pytest.mark.parametrize('filtered',[False,True])
def test_checkpoint_capabilities_are_checked_on_cpu_before_device_move(tmp_path,monkeypatch,filtered):
    pytest.importorskip('deepmd_lr')
    model=torch.nn.Linear(1,1)
    model.has_long_range=True;model.trained_charge_filter={'kind':'unsupported'} if filtered else None
    model.atomic_model=SimpleNamespace(descriptor=SimpleNamespace(has_message_passing=lambda:False))
    model.get_type_map=lambda:['H'];model.get_rcut=lambda:3.
    moves=[]
    monkeypatch.setattr(model,'to',lambda device:moves.append(device) or model)
    def original(path,device,head):
        assert device=='cpu'
        return model
    monkeypatch.setitem(sys.modules,'deepmd_lr.ase',SimpleNamespace(load_model=original))
    monkeypatch.setattr(backend,'plugin_identity',lambda:(tmp_path,{'deepmd_lr/ase.py':'a'*64}))
    monkeypatch.setattr(backend,'require_installed',lambda *a:None)
    path=tmp_path/'checkpoint';path.write_bytes(b'CPU loader source fixture')
    if filtered:
        with pytest.raises(ValueError,match='filters are unsupported'):
            backend.load_model(path,device='cuda:0',backend_options={'execution':'reference'})
        assert not moves
    else:
        loaded,metadata=backend.load_model(path,device='cuda:0',backend_options={'execution':'reference'})
        assert loaded is model and moves==['cuda:0']
        assert metadata['units']['force']=='eV/Angstrom' and metadata['precision_policy']['upstream_loaded_parameter_dtypes']


def test_unknown_nested_option_is_named():
    with pytest.raises(ValueError,match='unknown nested dpa4c options: unknown_option'):
        backend.validate_options(dict(dpa4c=dict(execution='reference',unknown_option=1024)))
