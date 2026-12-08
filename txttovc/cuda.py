"""Make pip-installed NVIDIA libraries (nvidia-cublas-cu12, ...) visible to CTranslate2.

CTranslate2 dlopen()s ``libcublas.so.12`` by name at runtime. The pip wheels put
those libraries in ``site-packages/nvidia/*/lib``, which is not on the loader's
search path. Loading them once with RTLD_GLOBAL registers their sonames in the
process, so the later dlopen() by name finds the copy that is already loaded.
"""

from __future__ import annotations

import ctypes
import logging
from pathlib import Path

log = logging.getLogger(__name__)
_done = False


def nvidia_lib_files() -> list[Path]:
    try:
        import nvidia  # namespace package created by the nvidia-* wheels
    except ImportError:
        return []
    files: list[Path] = []
    for base in getattr(nvidia, "__path__", []):
        for lib_dir in sorted(Path(base).glob("*/lib")):
            files.extend(sorted(p for p in lib_dir.glob("lib*.so*") if p.is_file()))
    return files


def preload() -> int:
    """Load every NVIDIA wheel library; returns how many were loaded."""
    global _done
    if _done:
        return 0
    _done = True
    pending = nvidia_lib_files()
    loaded = 0
    # Libraries depend on each other; keep retrying until no further progress.
    while pending:
        failed = []
        for path in pending:
            try:
                ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)
                loaded += 1
            except OSError:
                failed.append(path)
        if len(failed) == len(pending):
            for path in failed:
                log.debug("could not preload %s", path.name)
            break
        pending = failed
    log.debug("preloaded %d NVIDIA libraries", loaded)
    return loaded
