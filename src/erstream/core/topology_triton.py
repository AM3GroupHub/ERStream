# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""A2-style FP64 sparse-bin count/fill, no fixed degree or global adjacency.

Uses the two-pass traversal of the earlier GPU tile-neighbour kernel. Slot
metadata uses ERStream's sparse bins and wrapped coordinates; unlike the source
it supports open boundaries and repeated periodic images. No FP32 geometry.
"""
import triton
import triton.language as tl


@triton.jit
def query_kernel(X, K, CELL, IDS, IDX, START, COUNT, WRAP, COUNTS, OFF, SRC, IMG,
                 SLOTS: tl.constexpr, RC2: tl.constexpr, PERIODIC: tl.constexpr,
                 COUNT_ONLY: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    i = tl.load(IDX + row).to(tl.int64)
    px = tl.load(X + 3*i); py = tl.load(X + 3*i+1); pz = tl.load(X + 3*i+2)
    lane = tl.arange(0, BLOCK).to(tl.int64)
    total = tl.full((), 0, tl.int64)
    for slot in range(SLOTS):
        st = tl.load(START + row*SLOTS + slot)
        ct = tl.load(COUNT + row*SLOTS + slot)
        wx = tl.full((), 0, tl.int64); wy = wx; wz = wx
        if PERIODIC:
            wx = tl.load(WRAP + 3*(row*SLOTS+slot))
            wy = tl.load(WRAP + 3*(row*SLOTS+slot)+1)
            wz = tl.load(WRAP + 3*(row*SLOTS+slot)+2)
        begin = tl.full((), 0, tl.int64)
        while begin < ct:
            valid = begin + lane < ct
            j = tl.load(IDS + st + begin + lane, valid, 0).to(tl.int64)
            vx = tl.load(X+3*j, valid, 0)
            vy = tl.load(X+3*j+1, valid, 0)
            vz = tl.load(X+3*j+2, valid, 0)
            if PERIODIC:
                # Same operation order as wrapped Torch distance tests; disable FMA.
                vx += wx.to(tl.float64)*tl.load(CELL)
                vy += wy.to(tl.float64)*tl.load(CELL+4)
                vz += wz.to(tl.float64)*tl.load(CELL+8)
            vx -= px; vy -= py; vz -= pz
            keep = valid & ((vx*vx+vy*vy)+vz*vz < RC2) & ((j != i) | (wx != 0) | (wy != 0) | (wz != 0))
            flags = keep.to(tl.int64)
            if not COUNT_ONLY:
                e = tl.load(OFF+row) + total + tl.cumsum(flags)-1
                tl.store(SRC+e, j, keep)
                if PERIODIC:
                    tl.store(IMG+3*e, wx+tl.load(K+3*i)-tl.load(K+3*j, valid, 0), keep)
                    tl.store(IMG+3*e+1, wy+tl.load(K+3*i+1)-tl.load(K+3*j+1, valid, 0), keep)
                    tl.store(IMG+3*e+2, wz+tl.load(K+3*i+2)-tl.load(K+3*j+2, valid, 0), keep)
            total += tl.sum(flags)
            begin += BLOCK
    if COUNT_ONLY:
        tl.store(COUNTS+row, total)
