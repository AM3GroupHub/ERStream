# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Process startup policy, kept separate from numerical kernels."""
import multiprocessing
import os
from pathlib import Path


def _physical_tag(tag):
    """Name the cache after the physical GPU, so replica groups with their own CUDA_VISIBLE_DEVICES never share it."""
    tag = str(tag)
    visible = [v for v in os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',') if v.strip()]
    if tag.startswith('cuda') and visible:
        idx = int(tag.split(':')[1]) if ':' in tag else 0
        if idx < len(visible):
            return f'gpu-{visible[idx].strip()}'
    return tag.replace(':', '')


def configure_caches(tag='cuda0'):
    """Compiler caches under ERS_CACHE_DIR, one directory per rank.

    Ranks compile the same Triton kernels at the same time. A shared cache directory on a network
    file system then races (a rank reads a .so/.cubin another rank is still writing), so each device
    (one process per device, also across replica groups) gets its own directory. Caches set explicitly by the user are left alone.
    """
    root = Path(os.environ.get('ERS_CACHE_DIR', '~/.cache/erstream')).expanduser() / f'uid-{os.getuid()}'
    for key, subdir in (('TRITON_CACHE_DIR', 'triton'), ('TORCHINDUCTOR_CACHE_DIR', 'inductor')):
        owned = key in os.environ and os.environ.get(f'ERS_OWNS_{key}') == os.environ[key]
        if key in os.environ and not owned:
            continue
        path = root / subdir / _physical_tag(tag)
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
        os.environ[f'ERS_OWNS_{key}'] = str(path)


def check_spawn_guard():
    if getattr(multiprocessing.current_process(), '_inheriting', False):
        raise RuntimeError('ERStream devices>1 requires build_evaluator inside '
                           'if __name__ == "__main__": (multiprocessing spawn guard)')
