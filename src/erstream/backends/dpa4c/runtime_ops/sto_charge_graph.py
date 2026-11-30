# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Bounded regional CUDA Graph for a frozen, node-local charge head and its VJP.

Inputs and outputs are graph-owned. The executor copies results before replay;
no caller-visible tensor aliases a graph slot. At most two tile shapes are kept.
"""
import torch


class ChargeGraphs:
    def __init__(self):
        self.cache = {}
        self.captures = 0
        self.replays = 0

    def run(self, fit, features, types):
        signature = (id(fit), tuple(features.shape), features.dtype, features.device,
                     types.dtype, tuple((p.data_ptr(), p._version) for p in fit.parameters()))
        if signature not in self.cache:
            if len(self.cache) >= 2:
                # Shape/model transitions are outside the steady-state tile
                # loop. Complete the last consumer before releasing a pool.
                torch.cuda.current_stream(features.device).synchronize()
                self.cache.clear()
            leaf = torch.empty_like(features, memory_format=torch.contiguous_format).requires_grad_(True)
            node_types = torch.empty_like(types)
            with torch.no_grad():
                leaf.copy_(features)
                node_types.copy_(types)
            current = torch.cuda.current_stream(features.device)
            stream = torch.cuda.Stream(device=features.device)
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                for _ in range(3):
                    raw = fit.call_graph(leaf, node_types, gr=None)["charge"].reshape(-1)
                    (gradient,) = torch.autograd.grad(raw.sum(), leaf)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    raw = fit.call_graph(leaf, node_types, gr=None)["charge"].reshape(-1)
                    (gradient,) = torch.autograd.grad(raw.sum(), leaf)
            current.wait_stream(stream)
            # All tensors are retained with the graph until cache eviction.
            self.cache[signature] = (leaf, node_types, raw, gradient, graph)
            self.captures += 1
        leaf, node_types, raw, gradient, graph = self.cache[signature]
        with torch.no_grad():
            leaf.copy_(features)
            node_types.copy_(types)
        graph.replay()
        raw.record_stream(torch.cuda.current_stream(features.device))
        gradient.record_stream(torch.cuda.current_stream(features.device))
        self.replays += 1
        return raw, gradient
