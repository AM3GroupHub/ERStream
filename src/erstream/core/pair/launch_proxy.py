# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""CPU dispatch proxy, not a CUDA launch measurement (no device access)."""
from collections import Counter
import traceback

from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves
import torch


class LaunchProxy(TorchDispatchMode):
    """Count aten work and opaque compiled calls with nonempty outputs.

    Exclude allocation-only, view/metadata, and host scalar extraction ops.
    Include fills, copies, indexing, reductions, BLAS, FFT and elementwise work.
    One dispatch may launch zero, one, or multiple CUDA kernels; CPU/e3nn and
    CUDA/cuEquivariance have different graphs. Preserve the complete histogram
    so this reproducible proxy cannot be mistaken for a CUDA kernel count.
    """

    metadata = frozenset(('alias', 'as_strided', 'as_strided_', 'detach', 'detach_',
                          'empty', 'empty_like', 'empty_strided', 'expand', 'lift_fresh',
                          'lift_fresh_copy', 'new_empty', 'new_empty_strided', 'permute',
                          'resize_', 'select', 'slice', 'split', 'split_with_sizes',
                          'squeeze', 'squeeze_', 't', 'transpose', 'unbind', 'unfold',
                          'unsqueeze', 'unsqueeze_', 'view', 'view_as_real', 'view_as_complex', '_unsafe_view',
                          '_local_scalar_dense', 'is_same_size', 'sym_size', 'sym_stride'))

    def __init__(self, *, stacks=False):
        super().__init__()
        self.stacks = stacks
        self.callers = Counter()
        self.ops = Counter()
        self.excluded = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        name = func._schema.name
        data_work = ((name.startswith('aten::') and name.split('::')[1] not in self.metadata
                      or name.startswith(('erstream_epilogue::', 'erstream_chain::')))
                     and any(isinstance(t, torch.Tensor) and t.numel() for t in tree_leaves(result)))
        (self.ops if data_work else self.excluded)[str(func)] += 1
        if self.stacks and data_work:
            frames = []
            for frame in traceback.extract_stack()[:-1]:
                path = frame.filename.replace('\\', '/')
                for prefix in ('src/erstream/', 'mace_er/', 'mace/', 'e3nn/', 'torch/autograd/'):
                    if prefix in path:
                        frames.append(f'{prefix}{path.split(prefix, 1)[1]}:{frame.lineno}')
                        break
            node = torch._C._current_autograd_node()
            if node is not None:
                frames.append(f'autograd:{node.name()}')
            self.callers[(str(func), ' > '.join(frames))] += 1
        return result

    @property
    def total(self):
        return sum(self.ops.values())
