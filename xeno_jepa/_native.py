'''On-demand native builds shared by the JEPA projection and the XPv4 world engine.

Compiles a C translation unit with the system compiler into a cached shared
library (``.dll`` on Windows, ``.so`` elsewhere). The cache key covers the
compiler, the flags, the wrapper source and every dependency file, so a change
in any input triggers a rebuild instead of silently reusing a stale library.
'''

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
import warnings
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_IS_WINDOWS = os.name == 'nt'
_LIB_SUFFIX = '.dll' if _IS_WINDOWS else '.so'
_warned: set[str] = set()


def warn_once(message: str) -> None:
    '''Emit a runtime warning once per process.'''
    if message not in _warned:
        warnings.warn(message, RuntimeWarning, stacklevel=3)
        _warned.add(message)


def _cpu_has_avx2() -> bool:
    if _IS_WINDOWS:
        try:
            # PF_AVX2_INSTRUCTIONS_AVAILABLE = 40
            return bool(ctypes.windll.kernel32.IsProcessorFeaturePresent(40))
        except Exception:
            return False
    try:
        return 'avx2' in Path('/proc/cpuinfo').read_text(errors='ignore')
    except OSError:
        return False


def _find_compiler() -> str | None:
    for candidate in (os.environ.get('CC'), 'gcc', 'cc', 'clang'):
        if candidate and shutil.which(candidate):
            return shutil.which(candidate)
    return None


def build_shared(
    name: str,
    sources: list[Path],
    wrapper_c: str | None = None,
    depends: tuple[Path, ...] = (),
    extra_flags: tuple[str, ...] = (),
) -> Path | None:
    '''Compile ``sources`` (+ optional wrapper) into a cached shared library.

    Returns the library path, or ``None`` when no compiler is available or the
    build fails. ``depends`` files are hashed into the cache key but not compiled.
    '''
    compiler = _find_compiler()
    if compiler is None:
        return None
    flags = ['-O2', '-shared']
    if not _IS_WINDOWS:
        flags.append('-fPIC')
    if _cpu_has_avx2():
        flags += ['-mavx2', '-mfma']  # shortcut: assumes FMA wherever AVX2 is reported
    flags += list(extra_flags)

    key = hashlib.sha256()
    key.update(platform.platform().encode())
    key.update(compiler.encode())
    key.update(' '.join(flags).encode())
    key.update((wrapper_c or '').encode())
    for path in [*sources, *depends]:
        key.update(path.name.encode())
        key.update(path.read_bytes())
    digest = key.hexdigest()[:16]

    cache_dir = Path(tempfile.gettempdir()) / 'xeno_jepa_native'
    cache_dir.mkdir(parents=True, exist_ok=True)
    lib_path = cache_dir / f'{name}-{digest}{_LIB_SUFFIX}'
    if lib_path.exists():
        return lib_path

    cmd = [compiler, *flags]
    if wrapper_c is not None:
        wrapper_file = cache_dir / f'{name}-{digest}.c'
        wrapper_file.write_text(wrapper_c, encoding='utf-8')
        cmd.append(str(wrapper_file))
    cmd += [str(path) for path in sources]
    cmd += ['-lm', '-o', str(lib_path)]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return lib_path if lib_path.exists() else None


def load_jepa_projection() -> ctypes.CDLL | None:
    '''Build and load the native BF16 x FP32 projection primitive.

    Returns ``None`` (with a warning) when no compiler is available; callers
    then keep the pure-Python path.
    '''
    lib_path = build_shared('xeno_jepa_projection', [_ROOT / 'core' / 'xeno_jepa.c'])
    if lib_path is None:
        warn_once('xeno_jepa: no working C compiler, native projection disabled')
        return None
    lib = ctypes.CDLL(str(lib_path))
    f32 = ctypes.POINTER(ctypes.c_float)
    fn = lib.xeno_jepa_predict_bf16_avx2
    fn.argtypes = [f32, ctypes.POINTER(ctypes.c_uint16), f32, ctypes.c_int, ctypes.c_int]
    fn.restype = None
    fwd = lib.xeno_jepa_forward_bf16_avx2
    fwd.argtypes = [
        f32, f32, f32, f32,
        ctypes.POINTER(ctypes.c_uint16), f32,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    fwd.restype = None
    sig = lib.xeno_jepa_sigreg_bf16
    sig.argtypes = [ctypes.POINTER(ctypes.c_uint16), ctypes.c_int, ctypes.c_int]
    sig.restype = ctypes.c_float
    return lib
