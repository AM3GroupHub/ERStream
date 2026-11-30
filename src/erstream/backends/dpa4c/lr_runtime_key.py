# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Live evaluator identities for qualified frozen-model inference sessions.

The initial geometry identifies an NVE workload family, not every MD coordinate.
Mutable weights/buffers or cells invalidate that family. Uninitialized graphs
remain reference cases; this adapter does not invent an edge-capacity estimate.
"""
import hashlib
import json
import os
from pathlib import Path

from .lr_inference_plan import WorkloadKey


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def parameter_digest(model):
    """Verify trained parameter values once, independently of mutation versions."""
    import torch
    h=hashlib.sha256()
    for name,p in sorted(model.named_parameters()):
        name=name.replace('_orig_mod.','')
        h.update(json.dumps([name,list(p.shape),str(p.dtype)],separators=(',',':')).encode())
        raw=p.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        h.update(raw.numpy().tobytes())
    return h.hexdigest()


def frozen_signature(model):
    return tuple((name,id(t),t.data_ptr(),t._version) for name,t in
        [*model.named_parameters(),*model.named_buffers()])


class EvaluatorRuntimeKey:
    def __init__(self,evaluator,*,checkpoint:Path,candidate:Path,initial_positions,
                 package_manifest:Path,package_root:Path,environment_keys,
                 md_timestep_fs:float,strategy_family:bool=False,head=None):
        import numpy as np
        import torch
        from ase.data import atomic_numbers
        from deepmd_lr.ase import load_model
        self._prepared_key=None
        self.ev=evaluator
        self.checkpoint=checkpoint.resolve()
        self.checkpoint_sha256=hashlib.sha256(self.checkpoint.read_bytes()).hexdigest()
        self._checkpoint_stamp=self._stamp(self.checkpoint)
        from .build import read_native_record
        build=read_native_record(candidate)
        self.native_scope=build['scope']
        self.library=Path(build['library'])
        self.library_sha256=hashlib.sha256(self.library.read_bytes()).hexdigest()
        if self.library_sha256!=build['library_sha256']:raise ValueError('native identity mismatch')
        self.kernel_abi_sha256=self.library_sha256
        if strategy_family:
            from .lr_strategy_family import dpa4c_bec_family_sha256
            self.kernel_abi_sha256=dpa4c_bec_family_sha256(build)
        self.environment_keys=tuple(sorted(environment_keys))
        self.md_timestep_fs=float(md_timestep_fs)
        if self.md_timestep_fs<=0:raise ValueError('invalid MD timestep')
        oracle=load_model(str(self.checkpoint),device='cpu',**({'head':head} if head is not None else {}))
        actual=parameter_digest(evaluator.model);expected=parameter_digest(oracle)
        del oracle
        self.bound_checkpoint=(self.checkpoint_sha256 if actual==expected else
            digest(dict(checkpoint=self.checkpoint_sha256,actual_parameters=actual)))
        self._model_signature=frozen_signature(evaluator.model)
        self._cell_signature=self._tensor_signature(evaluator._cell_dev)
        descriptor=evaluator.model.atomic_model.descriptor
        self._descriptor_signature=(float(evaluator.model.get_rcut()),getattr(descriptor,'lmax',None),
            tuple(getattr(descriptor,'_compression_scalars',())),tuple(evaluator.model.get_type_map()))
        positions=np.asarray(initial_positions,dtype=np.float64).reshape(-1,3)
        if len(positions)!=evaluator.n_atoms:raise ValueError('initial geometry size mismatch')
        h=hashlib.sha256();h.update(positions.tobytes());h.update(np.asarray(evaluator.cell,dtype=np.float64).tobytes())
        try:numbers=np.array([atomic_numbers[evaluator.model.get_type_map()[t]] for t in evaluator.atype],dtype=np.int64)
        except KeyError:
            numbers=np.asarray(evaluator.atype,dtype=np.int64)
            h.update(json.dumps(evaluator.model.get_type_map()).encode())
        h.update(numbers.tobytes());self.geometry_sha256=h.hexdigest()
        self.package_manifest=package_manifest.resolve()
        manifest=json.loads(self.package_manifest.read_text())
        entries=manifest['optimized_python_sha256']
        for name,sha in entries.items():
            path=(package_root/name).resolve()
            if not path.is_relative_to(package_root.resolve()):raise ValueError('package identity path escapes root')
            if hashlib.sha256(path.read_bytes()).hexdigest()!=sha:raise ValueError('package identity mismatch: '+name)
        self.package_sha256=hashlib.sha256(json.dumps(entries,sort_keys=True).encode()).hexdigest()
        self._package_stamp=self._stamp(self.package_manifest)
        self._fitting=self._fitting_structure()
        properties=torch.cuda.get_device_properties(evaluator.home)
        uuid=str(properties.uuid)
        self.runtime_static=dict(torch=torch.__version__,gpu=properties.name,
            gpu_uuid=uuid if uuid.startswith('GPU-') else 'GPU-'+uuid)
        self.architecture='.'.join(map(str,torch.cuda.get_device_capability(evaluator.home)))

    @staticmethod
    def _stamp(path):
        s=path.stat();return (s.st_size,s.st_mtime_ns,s.st_ctime_ns)

    @staticmethod
    def _tensor_signature(t):return (id(t),t.data_ptr(),t._version)

    def _fitting_structure(self):
        from deepmd.kernels.cuda.graph_fitting import fitting_eligible,fitting_operator_arguments
        fit=self.ev.model.atomic_model.fitting_net
        if not fitting_eligible(fit):return dict(unsupported_fitting=type(fit).__qualname__,native_scope=self.native_scope)
        net=fitting_operator_arguments(fit)
        return dict(fitting=dict(input_width=int(net.weights[0].shape[0]),
            hidden_widths=[int(w.shape[1]) for w in net.weights],activation=int(net.activation),
            residuals=list(map(bool,net.residuals))),native_scope=self.native_scope)

    @staticmethod
    def _coordinate_digest(positions):
        import numpy as np
        import torch
        if isinstance(positions,torch.Tensor):positions=positions.detach().cpu().numpy()
        return hashlib.sha256(np.asarray(positions,dtype=np.float64).tobytes()).hexdigest()

    def prime_prepared_key(self,positions,key,details):
        """Use a graph-preflight identity once, only for its exact cold input."""
        if self.ev._partitions is not None or key.edge_slots<=0:
            raise ValueError('prepared key requires a discarded, measured graph')
        self._prepared_key=(self._coordinate_digest(positions),key,dict(details))

    def __call__(self,positions):
        import torch
        ev=self.ev
        if tuple(positions.shape)!=(ev.n_atoms,3):raise ValueError('coordinate shape mismatch')
        checkpoint=self.bound_checkpoint
        descriptor=ev.model.atomic_model.descriptor
        current_descriptor=(float(ev.model.get_rcut()),getattr(descriptor,'lmax',None),
            tuple(getattr(descriptor,'_compression_scalars',())),tuple(ev.model.get_type_map()))
        if (self._stamp(self.checkpoint)!=self._checkpoint_stamp or frozen_signature(ev.model)!=self._model_signature
                or current_descriptor!=self._descriptor_signature):
            checkpoint=digest(dict(bound=checkpoint,invalidated='checkpoint/model state changed'))
        reciprocal=ev.long_range_energy.serialize() if ev.long_range_energy is not None else {}
        mesh=tuple(reciprocal.get('mesh_dimensions') or (0,0,0))
        scalars=getattr(descriptor,'_compression_scalars',())
        field=None if ev.efield is None else dict(nonzero_field=True,signature=self._tensor_signature(ev.efield))
        physics=dict(reciprocal=reciprocal,skin=float(ev.skin),eps_inf=float(ev.eps_inf),efield=field,
            compression_stride=float(scalars[0]) if scalars else None,
            charge_spin=list(map(float,ev.charge_spin)),md_timestep_fs=self.md_timestep_fs,geometry_sha256=self.geometry_sha256)
        if self._tensor_signature(ev._cell_dev)!=self._cell_signature:physics['cell_changed']=True
        runtime=dict(self.runtime_static,package_manifest_sha256=self.package_sha256,
            execution_environment={k:os.environ.get(k) for k in self.environment_keys})
        if self._stamp(self.package_manifest)!=self._package_stamp:runtime['package_manifest_changed']=True
        if (torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32
                or torch.get_float32_matmul_precision()!='highest'):runtime['unqualified_math_mode']=True
        outputs=['energy','force']
        if ev.compute_virial:outputs.append('stress')
        outputs.append('charge')
        if ev.compute_born:outputs.append('bec')
        capacity=0;layout='uninitialized'
        parts=ev._partitions
        if parts is not None and len(parts)==1:
            nlist=parts[0].neighbor_list_on(ev.home)
            if nlist is not None:
                capacity=int(nlist.capacity)
                # The key declares the lowering's requested index ABI. Both
                # audited producers emit the same canonical destination rows;
                # the backend reconstructs them with int32 when activated.
                if (nlist.__class__.__module__ in ('deepmd_lr.nvalchemi.nlist','erstream.backends.dpa4c.runtime_ops._generated_destination_nlist')
                        and getattr(nlist,'_identity',False) and nlist.n_node==ev.n_atoms
                        and capacity<2**31):layout='canonical-int32'
                else:layout='unsupported-producer'
        self.last_details=dict(checkpoint_sha256=checkpoint,structure=self._fitting,physics=physics,runtime=runtime,edge_slots=capacity,graph_layout=layout)
        key=WorkloadKey(checkpoint,digest(self._fitting),digest(physics),digest(runtime),
            self.kernel_abi_sha256,self.architecture,ev.n_atoms,capacity,mesh,tuple(outputs),layout)
        return self._consume_prepared_key(positions,key)

    def _consume_prepared_key(self,positions,key):
        if self._prepared_key is not None:
            coordinate,prepared,details=self._prepared_key;self._prepared_key=None
            from dataclasses import replace
            if (key.graph_layout=='uninitialized' and key==replace(prepared,edge_slots=0,graph_layout='uninitialized')
                    and coordinate==self._coordinate_digest(positions)):
                self.last_details=details
                return prepared
        return key
