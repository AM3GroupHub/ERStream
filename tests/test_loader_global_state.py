# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Loading a MACE checkpoint must not change the caller's torch defaults."""
import pytest
import torch

from erstream.models import loader


def _state():
    return torch.get_default_dtype(), torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32


@pytest.mark.parametrize('fail', [False, True])
def test_mace_load_restores_dtype_and_tf32(monkeypatch, fail):
    seen = []

    def build(*args, **kwargs):
        seen.append(_state())
        if fail:
            raise ValueError('checkpoint rejected')
        return 'engine', {}

    monkeypatch.setattr(loader, '_build_mace', build)
    saved = _state()
    try:
        torch.set_default_dtype(torch.float32)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
        if fail:
            with pytest.raises(ValueError):
                loader._load_mace('model.model')
        else:
            assert loader._load_mace('model.model') == ('engine', {})
        assert seen == [(torch.float64, False, False)]
        assert _state() == (torch.float32, True, True)
    finally:
        torch.set_default_dtype(saved[0])
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved[1:]
