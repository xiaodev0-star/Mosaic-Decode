"""CUDA driver and NVRTC bindings for the active PyTorch context."""
from __future__ import annotations

import ctypes
from ctypes import byref, c_char_p, c_int, c_size_t, c_uint, c_void_p, POINTER
import hashlib
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
if sys.platform != "win32":
    raise RuntimeError("Mosaic Decode requires Windows x64 and NVIDIA CUDA")
CACHE = Path(os.environ["LOCALAPPDATA"]) / "Mosaic Decode" / "build"
CACHE.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
# library discovery
# --------------------------------------------------------------------------- #


def _find_nvrtc() -> str:
    cands = []
    try:
        import torch

        cands.append(Path(torch.__file__).parent / "lib")
    except Exception:
        pass
    if os.environ.get("CUDA_PATH"):
        cands.append(Path(os.environ["CUDA_PATH"]) / "bin")
    for d in cands:
        if not d.is_dir():
            continue
        for pat in ("nvrtc64_120_0.dll", "nvrtc64_12*.dll", "nvrtc64_*.dll"):
            hits = sorted(d.glob(pat))
            if hits:
                return str(hits[0])
    raise RuntimeError("nvrtc dll not found")


CUDA_SUCCESS = 0


class CudaError(RuntimeError):
    pass


def _check(res: int, what: str) -> None:
    if res != CUDA_SUCCESS:
        name = _cuGetErrorString(res) if _drv else f"code {res}"
        raise CudaError(f"{what} failed: {name}")


_drv = None
_nvrtc = None
_cuGetErrorString = lambda code: f"code {code}"  # noqa: E731  (replaced on init)


def _init_libs():
    global _drv, _nvrtc, _cuGetErrorString
    if _drv is not None:
        return
    _drv = ctypes.WinDLL("nvcuda.dll")
    fn = _drv.cuGetErrorString
    fn.restype = c_int
    fn.argtypes = [c_int, POINTER(c_char_p)]
    buf = c_char_p()

    def _err(code):
        fn(code, byref(buf))
        return buf.value.decode() if buf.value else f"code {code}"

    _cuGetErrorString = _err

    _nvrtc = ctypes.WinDLL(_find_nvrtc())


def nvrtc_error(res: int) -> str:
    fn = _nvrtc.nvrtcGetErrorString
    fn.restype = c_char_p
    fn.argtypes = [c_int]
    return fn(res).decode()


# --------------------------------------------------------------------------- #
# context / device
# --------------------------------------------------------------------------- #


class Cuda:
    """Thin wrapper over the pieces of the driver API the engine uses."""

    def __init__(self, device: int = 0):
        _init_libs()
        self.d = _drv
        self.dev = c_int()
        _check(self.d.cuInit(0), "cuInit")
        _check(self.d.cuDeviceGet(byref(self.dev), device), "cuDeviceGet")
        self.ctx = c_void_p()
        _check(self.d.cuCtxGetCurrent(byref(self.ctx)), "cuCtxGetCurrent")
        if not self.ctx.value:
            raise CudaError("No active PyTorch CUDA context")
        self.modules = {}
        self._setup_prototypes()

    def _c(self) -> None:
        """Make our context current again: importing torch/transformers in the
        same process can switch the current context to theirs."""
        self.d.cuCtxSetCurrent(self.ctx)

    def _setup_prototypes(self):
        d = self.d
        p = c_void_p
        d.cuInit.argtypes = [c_uint]
        d.cuDeviceGet.argtypes = [POINTER(c_int), c_int]
        d.cuCtxSetCurrent.argtypes = [p]
        d.cuModuleLoadData.argtypes = [POINTER(p), p]
        d.cuModuleGetFunction.argtypes = [POINTER(p), p, c_char_p]
        d.cuLaunchKernel.argtypes = [
            p, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, p, POINTER(p), POINTER(p)
        ]
    def load_module(self, name: str, image: bytes) -> None:
        self._c()
        mod = c_void_p()
        buf = (ctypes.c_char * len(image)).from_buffer_copy(image)
        _check(self.d.cuModuleLoadData(byref(mod), buf), f"cuModuleLoadData({name})")
        self.modules[name] = mod

    def func(self, name: str, modname: str | None = None):
        self._c()
        mod = self.modules[modname or name]
        fn = c_void_p()
        _check(self.d.cuModuleGetFunction(byref(fn), mod, name.encode()), f"cuModuleGetFunction({name})")
        return fn.value

    def launch(self, fn: int, grid, block, args, shared: int = 0, stream: int = 0) -> None:
        self._c()
        """args: list of ctypes instances; a bare Python int is treated as a device pointer."""
        holders = []
        for a in args:
            if isinstance(a, ctypes._SimpleCData):
                holders.append(a)
            elif isinstance(a, int):
                holders.append(c_void_p(a))
            elif isinstance(a, np.integer):
                holders.append(ctypes.c_int64(int(a)) if a.itemsize > 4 else ctypes.c_int32(int(a)))
            elif isinstance(a, np.floating):
                holders.append(ctypes.c_double(float(a)) if a.itemsize > 4 else ctypes.c_float(float(a)))
            elif isinstance(a, np.bool_):
                holders.append(ctypes.c_uint8(int(a)))
            else:
                raise TypeError(f"bad kernel arg {a!r}")
        n = len(holders)
        arr = (c_void_p * n)(*[ctypes.cast(byref(h), c_void_p) for h in holders])
        g = (grid + (1, 1, 1))[:3]
        b = (block + (1, 1, 1))[:3]
        _check(
            self.d.cuLaunchKernel(c_void_p(fn), g[0], g[1], g[2], b[0], b[1], b[2],
                                  shared, c_void_p(stream), arr, None),
            "cuLaunchKernel",
        )


def compile_kernel(cuda: Cuda, name: str, source: str, arch: str = "sm_89",
                   extra_opts: tuple[str, ...] = (), use_fast_math: bool = False) -> None:
    """Compile `source` with NVRTC and load it as module `name`.

    `source` is either a .cu file name under kernels/ or literal CUDA source.
    The cache key covers the *content*, so editing a kernel file invalidates it.
    """
    opts = [f"--gpu-architecture={arch}", "-default-device", "--std=c++17"]
    if use_fast_math:
        opts.append("--use_fast_math")
    opts += list(extra_opts)
    src = (ROOT / "kernels" / source).read_text() if source.endswith(".cu") else source
    key = hashlib.sha1((src + "|".join(opts)).encode()).hexdigest()[:16]
    cubin_path = CACHE / f"{name}_{key}.cubin"
    if cubin_path.exists():
        cuda.load_module(name, cubin_path.read_bytes())
        return

    prog = c_void_p()
    res = _nvrtc.nvrtcCreateProgram(byref(prog), src.encode(), f"{name}.cu".encode(), 0, None, None)
    if res != 0:
        raise CudaError(f"nvrtcCreateProgram: {nvrtc_error(res)}")
    c_opts = (c_char_p * len(opts))(*[o.encode() for o in opts])
    res = _nvrtc.nvrtcCompileProgram(prog, len(opts), c_opts)
    logsz = c_size_t()
    _nvrtc.nvrtcGetProgramLogSize(prog, byref(logsz))
    log = b""
    if logsz.value > 1:
        logbuf = (ctypes.c_char * logsz.value)()
        _nvrtc.nvrtcGetProgramLog(prog, logbuf)
        log = bytes(logbuf)
    if res != 0:
        raise CudaError(f"nvrtcCompileProgram({name}): {nvrtc_error(res)}\n{log.decode(errors='replace')}")

    sz = c_size_t()
    res = _nvrtc.nvrtcGetCUBINSize(prog, byref(sz))
    if res != 0 or sz.value == 0:
        raise CudaError(f"nvrtcGetCUBINSize({name}): {nvrtc_error(res)}")
    buf = (ctypes.c_char * sz.value)()
    _check_nvrtc(_nvrtc.nvrtcGetCUBIN(prog, buf), "nvrtcGetCUBIN")
    cubin = bytes(buf)
    cubin_path.write_bytes(cubin)
    cuda.load_module(name, cubin)


def _check_nvrtc(res: int, what: str) -> None:
    if res != 0:
        raise CudaError(f"{what}: {nvrtc_error(res)}")
