# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Exact signed-byte image packets and FP64 geometry replay qualification.

This owned path replaces retained vectors with a private marker and images.
Device CSR owns tile origins; one warp cooperates on each node row.
Workspace has an enforced degree bound.
Packed images are integers, not quantized Cartesian vectors. Overflow aborts
before descriptor evaluation. Producer storage removal is a separate pass.
"""
import ast
from contextlib import contextmanager
import torch
import warp as wp

DEGREE_BOUND = 128


@wp.kernel
def enforce_degree(rows: wp.array(dtype=wp.int64), flag: wp.array(dtype=wp.int32)):
    node = wp.tid()
    if rows[node+1]-rows[node] > wp.int64(DEGREE_BOUND):
        wp.atomic_max(flag, 0, wp.int32(2))


@wp.kernel
def regenerate(positions:wp.array(dtype=wp.vec3d),cell:wp.array(dtype=wp.mat33d),
               sources:wp.array(dtype=wp.int32),packets:wp.array(dtype=wp.int32),
               rows:wp.array(dtype=wp.int64),out:wp.array(dtype=wp.vec3f),
               node_begin:wp.int32,edge_begin:wp.int64):
    edge_begin=rows[node_begin]
    node,lane=wp.tid()
    center=node+node_begin
    edge=rows[center]+wp.int64(lane)
    while edge<rows[center+1]:
        packet=packets[edge]
        image=wp.vec3i((packet & 255)-128,((packet >> 8) & 255)-128,((packet >> 16) & 255)-128)
        sh=wp.vec3d(wp.float64(image[0]),wp.float64(image[1]),wp.float64(image[2]))
        v=positions[sources[edge]]-positions[center]+wp.transpose(cell[0])*sh
        out[edge-edge_begin]=wp.vec3f(wp.float32(v[0]),wp.float32(v[1]),wp.float32(v[2]))
        edge+=wp.int64(32)


def lower_packets(source):
    tree=ast.parse(source);count=0
    class Pack(ast.NodeTransformer):
        def visit_FunctionDef(self,node):
            nonlocal count
            if node.name!='_direct_csr_kernel':return self.generic_visit(node)
            node.args.args.extend(ast.parse('def f(edge_packets: wp.array(dtype=wp.int32), image_overflow: wp.array(dtype=wp.int32)): pass').body[0].args.args)
            class Stores(ast.NodeTransformer):
                def visit_Assign(self,statement):
                    nonlocal count
                    if len(statement.targets)==1 and ast.unparse(statement.targets[0])=='image':
                        count+=1
                        extra=ast.parse('''if image[0] < -128 or image[0] > 127 or image[1] < -128 or image[1] > 127 or image[2] < -128 or image[2] > 127:
    wp.atomic_max(image_overflow,0,wp.int32(1))
else:
    edge_packets[e] = (image[0]+128) | ((image[1]+128) << 8) | ((image[2]+128) << 16)
''').body
                        return [statement,*extra]
                    return self.generic_visit(statement)
            return Stores().visit(node)
    tree=Pack().visit(tree)
    if count!=2:raise ValueError('two-endpoint image producer changed')
    target = next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='_direct_csr_kernel')
    removed = dict(vector=0, sh=0, v=0)
    class Elide(ast.NodeTransformer):
        def visit_Assign(self,node):
            text=ast.unparse(node.targets[0])
            if text=='edge_vectors[e]':removed['vector']+=1;return None
            if text in ('sh','v'):removed[text]+=1;return None
            return self.generic_visit(node)
    Elide().visit(target)
    if removed != dict(vector=2, sh=2, v=2):raise ValueError('vector-only geometry producer changed')
    return ast.unparse(ast.fix_missing_locations(tree))+'\n'


@contextmanager
def packet_query():
    from erstream.backends.dpa4c.runtime_ops import dpa4clr_direct_csr as direct
    original_generate,original_launch=direct.generate_kernel,direct.launch
    original_producer=direct.lower_producer
    current=dict(nlist=None,positions=None,cell=None)
    record=dict(fill_calls=0,overflow_checks=0,packet_bytes=0,
                contract='signed three-byte image encoding in one INT32; range checked before consumer; private vector marker; canonical native tile consumers only')
    direct.generate_kernel=lambda source:lower_packets(original_generate(source))
    def producer(source):
        result=original_producer(source)
        old='self.edge_vec32 = torch.zeros((cap, 3), dtype=torch.float32, device=dev)'
        if result.count(old)!=1:raise ValueError('vector allocation contract changed')
        result=result.replace(old,'self.edge_vec32 = torch.zeros((1, 3), dtype=torch.float32, device=dev)')
        tree=ast.parse(result);removed=0
        class Clear(ast.NodeTransformer):
            def visit_FunctionDef(self,node):
                nonlocal removed
                if node.name!='_clear_guards':return self.generic_visit(node)
                class Stores(ast.NodeTransformer):
                    def visit_Assign(self,statement):
                        nonlocal removed
                        if ast.unparse(statement.targets[0])=='vectors[e]':removed+=1;return None
                        return self.generic_visit(statement)
                return Stores().visit(node)
        tree=Clear().visit(tree)
        if removed!=1:raise ValueError('vector guard writer changed')
        guard='        vectors[e] = wp.vec3f(0.0, 0.0, 0.0)'
        if result.count(guard)!=1:raise ValueError('vector guard source formatting changed')
        return result.replace(guard,'        # Private geometry marker has no per-edge guard storage.')
    direct.lower_producer=producer

    def launch(nlist,pos,box,*,raw=None,count_only=True):
        if not hasattr(nlist,'_packet_overflow'):
            nlist._packet_overflow=torch.zeros(1,dtype=torch.int32,device=nlist.device)
        if not count_only:
            if not hasattr(nlist,'_image_packets') or len(nlist._image_packets)!=nlist.capacity:
                nlist._image_packets=torch.empty(nlist.capacity,dtype=torch.int32,device=nlist.device)
            nlist._packet_overflow.zero_()
        old=wp.launch
        target=direct.ACTIVE['module'].make_direct_csr_kernel(count_only)
        def augmented(kernel,*args,**kwargs):
            if kernel is target:
                values=list(kwargs['inputs'])
                if len(values)!=20:raise ValueError('direct CSR launch input ABI changed')
                values.extend([None if count_only else wp.from_torch(nlist._image_packets,dtype=wp.int32,requires_grad=False,return_ctype=True),
                               wp.from_torch(nlist._packet_overflow,dtype=wp.int32,requires_grad=False,return_ctype=True)])
                kwargs['inputs']=values
            return old(kernel,*args,**kwargs)
        wp.launch=augmented
        try:result=original_launch(nlist,pos,box,raw=raw,count_only=count_only)
        finally:wp.launch=old
        if not count_only:
            with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(nlist.device))):
                wp.launch(enforce_degree, dim=nlist.n_node, inputs=[wp.from_torch(nlist.destination_row_ptr, dtype=wp.int64), wp.from_torch(nlist._packet_overflow, dtype=wp.int32)], device=str(nlist.device))
            record['overflow_checks']+=1
            if nlist._packet_overflow.item():raise RuntimeError('periodic image or degree workspace bound exceeded; no unchecked consumer admitted')
            current.update(nlist=nlist,positions=pos if raw is None else raw,cell=box)
            record['fill_calls']+=1;record['packet_bytes']=nlist._image_packets.numel()*4
        return result
    direct.launch=launch
    try:yield current,record
    finally:direct.generate_kernel=original_generate;direct.launch=original_launch;direct.lower_producer=original_producer


@contextmanager
def regenerated_vector_tiles(current):
    import importlib
    graph=importlib.import_module('deepmd.kernels.cuda.dpa4c.graph_compress')
    original=graph.dpa4c_graph_compress;owner=original.__self__
    native_reverse=owner.tile_operation;previous_forward=None
    workspace=None;cached=None
    record=dict(calls=0,forward_tiles=0,reverse_tiles=0,regenerations=0,csr_host_copies=0,
                geometry_max_abs_error=None,bitwise_checks=0,workspace_peak_bytes=0,
                full_vector_allocation_removed=True,regeneration_lanes=32,contract='integer image replay with producer FP64 expression then FP32 conversion; geometry oracle qualified separately; device CSR origin; degree bound 128 enforced before consumers; no CSR host copies')

    def vectors(begin,count,oracle):
        nonlocal workspace,cached
        if cached is not None and cached[:2]==(begin,count):return cached[2:]
        start=-1;size=count*DEGREE_BOUND
        if workspace is None or len(workspace)<size:
            cached=None
            workspace=None
            workspace=torch.empty((size,3),device=oracle.device,dtype=torch.float32)
            record['workspace_peak_bytes']=workspace.numel()*4
        out=workspace[:size];nlist=current['nlist']
        def view(tensor,dtype):return wp.from_torch(tensor,dtype=dtype,requires_grad=False,return_ctype=True)
        with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(oracle.device))):
            wp.launch(regenerate,dim=(count,32),inputs=[view(current['positions'],wp.vec3d),view(current['cell'].reshape(1,3,3),wp.mat33d),
                view(nlist.edge_index[0],wp.int32),view(nlist._image_packets,wp.int32),view(nlist.destination_row_ptr,wp.int64),view(out,wp.vec3f),begin,0],device=str(oracle.device))
        record['regenerations']+=1
        cached=(begin,count,out,start)
        return out,start

    def prepare(*args,**kwargs):
        nonlocal cached,previous_forward
        result=original(*args,**kwargs)
        from erstream.backends.dpa4c.runtime_ops import sto_inference_executor as base
        invocation=base.ACTIVE.get()
        if invocation is None or not owner.record.get('tile_edge_vector_origin'):raise RuntimeError('edge-origin ABI required')
        if current['nlist'] is None:raise RuntimeError('no packet geometry owner')
        cached=None
        native_forward=owner.forward_tile;previous_forward=native_forward
        def forward(*inputs):
            out,start=vectors(int(inputs[-2]),int(inputs[-1]),inputs[0])
            values=list(inputs);values[0]=out;record['forward_tiles']+=1
            return native_forward(*values,start)
        owner.forward_tile=forward;record['calls']+=1
        return result
    def reverse(*args):
        out,start=vectors(int(args[-5]),int(args[-4]),args[5]);values=list(args);values[5]=out
        record['reverse_tiles']+=1;return native_reverse(*values,start)
    graph.dpa4c_graph_compress=prepare;owner.tile_operation=reverse
    try:yield record
    finally:
        graph.dpa4c_graph_compress=original;owner.tile_operation=native_reverse
        if previous_forward is not None:owner.forward_tile=previous_forward
