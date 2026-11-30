# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Verified saved-moment descriptor replay with explicitly owned tile outputs."""
import hashlib
from pathlib import Path
from ..build import read_native_record
from ..native_loader import load_library_once


class StateReadoutProgram:
    def __init__(self, build):
        import torch
        self.root = Path(build).resolve()
        self.record = read_native_record(self.root)
        if self.record['status'] != 'built':
            raise ValueError('state readout is not built')
        paths = [(self.root / name, digest) for name, digest in self.record['source_sha256'].items()]
        paths.append((Path(self.record['library']), self.record['library_sha256']))
        for path, digest in paths:
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError('state readout source/library drift: ' + str(path))
        load_library_once(self.record['library'], namespace=self.record['namespace'],
                          expected_sha256=self.record['library_sha256'])
        self.operation = getattr(torch.ops, self.record['namespace']).readout

    def prepare(self, invocation):
        import torch
        # C32/L2 OutputDivisor precedes the final 32 type-embedding features.
        # Own the copy before the descriptor is donated to the Born derivative.
        if invocation.descriptor is None or invocation.descriptor.shape[1] != 144:
            raise ValueError('unsupported descriptor feature layout')
        # .contiguous() alone can alias a one-node descriptor slice.
        return invocation.descriptor[:, 110:112].detach().clone(memory_format=torch.contiguous_format)

    def tile(self, invocation, divisors, begin, count):
        # The original forward validates type values and the constants. Preserve
        # its exact tensor owners; never infer constants from model/material names.
        inputs = invocation.inputs
        if inputs is None or invocation.state is None or inputs[20] != 2 or inputs[16].numel():
            raise ValueError('saved-state replay requires retained C32/L2 non-spin invocation')
        if inputs[9].shape[1] != 32:
            raise ValueError('unsupported scalar channel width')
        return self.operation(invocation.state, inputs[5], inputs[9], inputs[10],
                              inputs[14], inputs[15], divisors, begin, count)
