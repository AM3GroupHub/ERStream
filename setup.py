# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Build step that packages the DPA4C-ER native sources; all metadata is in pyproject.toml."""
import importlib.util
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py


class BuildPy(build_py):
    """Generate the packaged source data without importing ERStream or the plugin."""

    def run(self):
        super().run()
        root = Path(__file__).resolve().parent
        spec = importlib.util.spec_from_file_location('erstream_build_resources',
            root / 'src/erstream/backends/dpa4c/resources.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        destination = Path(self.build_lib) / 'erstream/backends/dpa4c/_resources'
        # setuptools can rerun build_py in the same build directory.
        if destination.exists():
            module.generate_resources(root, destination, check=True)
        else:
            module.generate_resources(root, destination)


setup(cmdclass={'build_py': BuildPy})
