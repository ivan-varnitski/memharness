"""Fixtures for tests in more than one directory."""

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

if sys.platform == "win32":
    _symlink = os.symlink

    def _symlink_or_skip(*args: Any, **options: Any) -> None:
        """Skip a test that needs a link where Windows does not let this user create one."""
        try:
            _symlink(*args, **options)
        except OSError as error:
            # 1314: a required privilege is not held. pytest copes itself without its `...current`.
            if error.winerror != 1314 or str(args[1]).endswith("current"):
                raise
            pytest.skip("creating links needs the Developer Mode of Windows, or an administrator")

    os.symlink = _symlink_or_skip


@pytest.fixture(scope="session")
def augworld() -> ModuleType:
    """The invented data and fake models of the augmentation suite (`augworld.py`).

    Loaded by path, because the test directories are no packages.
    """
    name = "augworld"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name("augworld.py"))
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]
