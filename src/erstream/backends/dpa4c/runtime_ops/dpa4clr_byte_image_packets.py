# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Exact one-byte image packets for guarded periodic geometry replay.

Three two-bit fields encode images in [-1, 1]. Out-of-range images abort
before descriptor consumption. Source IDs and global CSR offsets are unchanged.
The original FP64 geometry expression and FP32 conversion are preserved.
"""
import ast
from contextlib import contextmanager
import hashlib
from pathlib import Path

LAYOUT = 'exact-uint8-three-axis-images-minus1-plus1-v1'


def once(source, old, new):
    if source.count(old) != 1:
        raise ValueError('byte image source contract changed: ' + old)
    return source.replace(old, new)


def lower_query(source):
    from erstream.backends.dpa4c.runtime_ops import dpa4clr_segmented_edges as segmented
    tree = ast.parse(source)
    kernels = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == '_direct_csr_kernel']
    if len(kernels) != 1:
        raise ValueError('unique image producer required')
    args = [arg for arg in kernels[0].args.args if arg.arg == 'edge_packets']
    if len(args) != 1 or ast.unparse(args[0].annotation) != 'wp.array(dtype=wp.uint8)':
        raise ValueError('byte image producer annotation changed')
    args[0].annotation = ast.parse('wp.array(dtype=wp.int32)', mode='eval').body
    lowered = ast.parse(segmented.lower_query(ast.unparse(ast.fix_missing_locations(tree))))
    arg = next(arg for node in ast.walk(lowered) if isinstance(node, ast.FunctionDef) and node.name == '_direct_csr_kernel'
               for arg in node.args.args if arg.arg == 'edge_packets')
    if ast.unparse(arg.annotation) != 'wp.array2d(dtype=wp.int32)':
        raise ValueError('segmented image producer annotation changed')
    arg.annotation = ast.parse('wp.array2d(dtype=wp.uint8)', mode='eval').body
    return ast.unparse(ast.fix_missing_locations(lowered)) + '\n'


def edge_view(tensor, dtype, *, return_ctype=True):
    import torch
    import warp as wp
    from erstream.backends.dpa4c.runtime_ops.dpa4clr_segmented_edges import SEGMENT_WIDTH, EDGE_LIMIT
    allowed = (tensor.dtype == torch.int32 and dtype == wp.int32) or (tensor.dtype == torch.uint8 and dtype == wp.uint8)
    if (not allowed or tensor.ndim != 1 or not tensor.is_contiguous()
            or tensor.numel() % SEGMENT_WIDTH or tensor.numel() >= EDGE_LIMIT):
        raise ValueError('owned segmented INT32 source or UINT8 image payload required')
    return wp.from_torch(tensor.reshape(-1, SEGMENT_WIDTH), dtype=dtype,
                         requires_grad=False, return_ctype=return_ctype)


def lower_packet_program(source):
    source = once(source,
        'from erstream.backends.dpa4c.runtime_ops.dpa4clr_segmented_edges import edge_view, lower_query as segmented_query',
        'from erstream.backends.dpa4c.runtime_ops.dpa4clr_byte_image_packets import edge_view, lower_query as segmented_query')
    source = once(source, 'packets:wp.array2d(dtype=wp.int32)', 'packets:wp.array2d(dtype=wp.uint8)')
    source = once(source,
        'packet=packets[wp.int32(edge >> wp.int64(20)),wp.int32(edge & wp.int64(1048575))]',
        'packet=wp.int32(packets[wp.int32(edge >> wp.int64(20)),wp.int32(edge & wp.int64(1048575))])')
    source = once(source,
        'image=wp.vec3i((packet & 255)-128,((packet >> 8) & 255)-128,((packet >> 16) & 255)-128)',
        'image=wp.vec3i((packet & 3)-1,((packet >> 2) & 3)-1,((packet >> 4) & 3)-1)')
    source = once(source, 'def f(edge_packets: wp.array(dtype=wp.int32),', 'def f(edge_packets: wp.array(dtype=wp.uint8),')
    source = once(source,
        'image[0] < -128 or image[0] > 127 or image[1] < -128 or image[1] > 127 or image[2] < -128 or image[2] > 127',
        'image[0] < -1 or image[0] > 1 or image[1] < -1 or image[1] > 1 or image[2] < -1 or image[2] > 1')
    source = once(source,
        'edge_packets[e] = (image[0]+128) | ((image[1]+128) << 8) | ((image[2]+128) << 16)',
        'edge_packets[e] = wp.uint8((image[0]+1) | ((image[1]+1) << 2) | ((image[2]+1) << 4))')
    source = once(source,
        'nlist._image_packets=torch.empty(nlist.capacity,dtype=torch.int32,device=nlist.device)',
        'nlist._image_packets=torch.empty(nlist.capacity,dtype=torch.uint8,device=nlist.device)')
    old = 'edge_view(nlist._image_packets,wp.int32)'
    if source.count(old) != 2:
        raise ValueError('both byte-image consumer views required')
    source = source.replace(old, 'edge_view(nlist._image_packets,wp.uint8)')
    source = once(source, "record['packet_bytes']=nlist._image_packets.numel()*4", "record['packet_bytes']=nlist._image_packets.numel()")
    source = once(source,
        "contract='signed three-byte image encoding in one INT32; range checked before consumer; private vector marker; canonical native tile consumers only'",
        "contract='exact UINT8 image encoding for each axis in [-1,1]; range checked before consumer; original FP64 geometry expression and INT32 source IDs'")
    # An unsupported image range is a plan restriction, not a numerical error.
    # Do not reinterpret the separate degree-workspace overflow as a fallback.
    source = once(source,
        "if nlist._packet_overflow.item():raise RuntimeError('periodic image or degree workspace bound exceeded; no unchecked consumer admitted')",
        "overflow=int(nlist._packet_overflow.item())\n"
        "            if overflow==1:\n"
        "                from erstream.backends.dpa4c.lr_inference_executor import UnsupportedPlan\n"
        "                raise UnsupportedPlan('periodic image outside exact UINT8 plan range [-1,1]')\n"
        "            if overflow:raise RuntimeError('degree workspace bound exceeded; no unchecked consumer admitted')")
    compile(source, '<exact-byte-image-packets>', 'exec')
    return source


@contextmanager
def byte_image_packets(output):
    from erstream.backends.dpa4c.runtime_ops import dpa4clr_segmented_edges as segmented
    original = segmented.packet_program
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    record = dict(programs=[], restored=False, image_bytes_per_slot=1,
                  image_range=[-1, 1], storage=LAYOUT,
                  contract='owned UINT8 integer images; checked before every consumer; source IDs and FP64 geometry expression unchanged')
    def lower(source):
        parent = original(source)
        generated = lower_packet_program(parent)
        path = output / 'byte_image_packets.py'
        path.write_text(generated)
        record['programs'].append(dict(path=str(path.resolve()),
            source_sha256=hashlib.sha256(source.encode()).hexdigest(),
            parent_sha256=hashlib.sha256(parent.encode()).hexdigest(),
            lowered_sha256=hashlib.sha256(generated.encode()).hexdigest()))
        return generated
    segmented.packet_program = lower
    try:
        yield record
    finally:
        segmented.packet_program = original
        record['restored'] = True
