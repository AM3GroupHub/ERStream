# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Trusted checkpoint loading with scoped legacy global resolution.

Only load trusted group checkpoints: pickle can execute arbitrary code.
"""
import pickle

import torch


class Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == 'mace_lr.mixed_precision':
            module = 'erstream.compat.mixed_precision'
        elif module == 'spice_isolated':
            module = 'erstream.compat.spice_isolated'
        elif module == 'mace_lr' or module.startswith('mace_lr.'):
            # Models saved by mace-lr, the former name of mace-er.
            module = 'mace_er' + module[len('mace_lr'):]
            name = {'MACELR': 'MACEER'}.get(name, name)
        return super().find_class(module, name)


# torch.load accepts a module exposing the standard pickle API and an Unpickler.
class _Pickle:
    __name__ = 'erstream.compat.checkpoint'
    Unpickler = Unpickler
    load = staticmethod(pickle.load)
    loads = staticmethod(pickle.loads)
    dump = staticmethod(pickle.dump)
    dumps = staticmethod(pickle.dumps)


def load_checkpoint(path, device='cpu'):
    import mace_er  # registers the model classes

    del mace_er
    return torch.load(path, map_location=device, weights_only=False, pickle_module=_Pickle).to(device)
