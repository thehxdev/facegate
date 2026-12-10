import ctypes
import os
import sys
from typing import Sequence


def preload_cuda_libraries() -> bool:
    """Preload NVIDIA cuDNN and cuBLAS shared libraries into global symbol table.

    When onnxruntime-gpu runs on Linux without system-installed cuDNN in /usr/lib,
    preloading libcudnn.so and libcublas.so from the Python environment ensures
    CUDAExecutionProvider loads convolution and gemm kernels without dlopen errors.
    """
    if sys.platform != "linux":
        return False

    loaded_any = False
    try:
        import nvidia.cublas  # type: ignore
        cublas_paths = getattr(nvidia.cublas, "__path__", [])
        if cublas_paths:
            cublas_lib_dir = os.path.join(list(cublas_paths)[0], "lib")
            for lib_name in ["libcublasLt.so.12", "libcublas.so.12"]:
                p = os.path.join(cublas_lib_dir, lib_name)
                if os.path.exists(p):
                    try:
                        ctypes.CDLL(p, mode=ctypes.RTLD_GLOBAL)
                        loaded_any = True
                    except OSError:
                        pass
    except ImportError:
        pass

    try:
        import nvidia.cudnn  # type: ignore
        cudnn_paths = getattr(nvidia.cudnn, "__path__", [])
        if cudnn_paths:
            cudnn_lib_dir = os.path.join(list(cudnn_paths)[0], "lib")

            # onnxruntime dlopen looks for libcudnn.so or libcudnn.so.9
            so_symlink = os.path.join(cudnn_lib_dir, "libcudnn.so")
            so_real = os.path.join(cudnn_lib_dir, "libcudnn.so.9")
            if os.path.exists(so_real) and not os.path.exists(so_symlink):
                try:
                    os.symlink("libcudnn.so.9", so_symlink)
                except OSError:
                    pass

            for lib_name in [
                "libcudnn_ops.so.9",
                "libcudnn_cnn.so.9",
                "libcudnn_adv.so.9",
                "libcudnn.so.9",
                "libcudnn.so",
            ]:
                p = os.path.join(cudnn_lib_dir, lib_name)
                if os.path.exists(p):
                    try:
                        ctypes.CDLL(p, mode=ctypes.RTLD_GLOBAL)
                        loaded_any = True
                    except OSError:
                        pass
    except ImportError:
        pass

    # cuRAND / cuFFT / CUDA runtime / NVRTC are dlopen'd by the ORT CUDA
    # provider as well; preload them so no system CUDA install is required.
    for mod_name, lib_names in (
        ("nvidia.cuda_runtime", ["libcudart.so.12"]),
        ("nvidia.curand", ["libcurand.so.10"]),
        ("nvidia.cufft", ["libcufft.so.11"]),
        ("nvidia.cuda_nvrtc", ["libnvrtc.so.12"]),
    ):
        try:
            import importlib

            mod = importlib.import_module(mod_name)
            mod_paths = getattr(mod, "__path__", [])
            if not mod_paths:
                continue
            lib_dir = os.path.join(list(mod_paths)[0], "lib")
            for lib_name in lib_names:
                p = os.path.join(lib_dir, lib_name)
                if os.path.exists(p):
                    try:
                        ctypes.CDLL(p, mode=ctypes.RTLD_GLOBAL)
                        loaded_any = True
                    except OSError:
                        pass
        except ImportError:
            continue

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
