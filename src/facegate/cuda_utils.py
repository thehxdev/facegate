import ctypes
import importlib
import os
import sys
from typing import Sequence

# Shared libraries the ORT CUDA provider dlopen()s. onnxruntime-gpu wheels ship
# them under nvidia.<module>/lib, so no system-wide CUDA install is required.
_PRELOAD_MODULES = {
    "nvidia.cublas": ["libcublasLt.so.12", "libcublas.so.12"],
    "nvidia.cudnn": [
        "libcudnn_ops.so.9",
        "libcudnn_cnn.so.9",
        "libcudnn_adv.so.9",
        "libcudnn.so.9",
        "libcudnn.so",
    ],
    "nvidia.cuda_runtime": ["libcudart.so.12"],
    "nvidia.curand": ["libcurand.so.10"],
    "nvidia.cufft": ["libcufft.so.11"],
    "nvidia.cuda_nvrtc": ["libnvrtc.so.12"],
}


def _module_lib_dir(module_name: str) -> str | None:
    """Return the ``lib`` directory of an installed ``nvidia.*`` wheel."""
    try:
        module = importlib.import_module(module_name)
    except ImportError:
        return None
    paths = getattr(module, "__path__", None)
    if not paths:
        return None
    return os.path.join(list(paths)[0], "lib")


def _preload_from(lib_dir: str, names: Sequence[str]) -> bool:
    loaded = False
    for name in names:
        path = os.path.join(lib_dir, name)
        if not os.path.exists(path):
            continue
        try:
            ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
            loaded = True
        except OSError:
            pass
    return loaded


def _ensure_cudnn_soname(lib_dir: str) -> None:
    """Create libcudnn.so -> libcudnn.so.9 if the wheel only ships the versioned file."""
    link = os.path.join(lib_dir, "libcudnn.so")
    target = "libcudnn.so.9"
    if os.path.exists(os.path.join(lib_dir, target)) and not os.path.exists(link):
        try:
            os.symlink(target, link)
        except OSError:
            pass


def preload_cuda_libraries() -> bool:
    """Preload NVIDIA shared libraries into the global symbol table.

    When onnxruntime-gpu runs on Linux without system-installed cuDNN in
    /usr/lib, preloading the libraries from the Python environment lets the
    CUDAExecutionProvider load convolution and gemm kernels without dlopen
    errors. Returns True if at least one library was loaded.
    """
    if sys.platform != "linux":
        return False

    loaded_any = False
    for module_name, lib_names in _PRELOAD_MODULES.items():
        lib_dir = _module_lib_dir(module_name)
        if lib_dir is None:
            continue
        if module_name == "nvidia.cudnn":
            _ensure_cudnn_soname(lib_dir)
        loaded_any = _preload_from(lib_dir, lib_names) or loaded_any
    return loaded_any


def resolve_execution_providers(device: str = "auto") -> list[str]:
    """Resolve ONNX Runtime execution providers based on target device.

    Parameters
    ----------
    device : str
        Target device: 'auto', 'gpu' (or 'cuda'), or 'cpu'.

    Returns
    -------
    list[str]
        Ordered list of execution provider names for ONNX Runtime.
    """
    dev = device.lower().strip()
    if dev not in ("auto", "gpu", "cuda", "cpu"):
        raise ValueError(
            f"Invalid device '{device}'. Supported options are 'auto', 'gpu', 'cuda', 'cpu'."
        )

    if dev == "cpu":
        return ["CPUExecutionProvider"]

    # For auto or gpu: preload cuDNN/cuBLAS if available
    preload_cuda_libraries()

    try:
        import onnxruntime as ort  # type: ignore
        avail_providers = ort.get_available_providers()
    except ImportError:
        avail_providers = ["CPUExecutionProvider"]

    has_cuda = "CUDAExecutionProvider" in avail_providers

    if dev in ("gpu", "cuda"):
        if not has_cuda:
            raise RuntimeError(
                "GPU/CUDA execution was explicitly requested, but CUDAExecutionProvider "
                f"is not available in the installed onnxruntime. (Available: {avail_providers}).\n"
                "To enable GPU acceleration, install onnxruntime-gpu: uv add onnxruntime-gpu"
            )
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]

    # dev == 'auto'
    if has_cuda:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def get_active_device_name(providers: Sequence[str]) -> str:
    """Format active provider list into readable device descriptor."""
    if not providers:
        return "Unknown"
    first = providers[0]
    if first == "CUDAExecutionProvider":
        return "GPU (CUDAExecutionProvider)"
    elif first == "TensorrtExecutionProvider":
        return "GPU (TensorrtExecutionProvider)"
    elif first == "CPUExecutionProvider":
        return "CPU (CPUExecutionProvider)"
    return f"{first}"
