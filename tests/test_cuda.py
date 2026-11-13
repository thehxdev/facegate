import pytest

from facegate.cuda_utils import get_active_device_name, preload_cuda_libraries, resolve_execution_providers


def test_preload_cuda_libraries_runs_without_crashing():
    # Should safely return a boolean whether libraries were found/loaded or not
    result = preload_cuda_libraries()
    assert isinstance(result, bool)


def test_resolve_execution_providers_cpu():
    providers = resolve_execution_providers("cpu")
    assert providers == ["CPUExecutionProvider"]


def test_resolve_execution_providers_gpu_or_auto():
    # In an environment with CUDA available, auto/gpu should resolve CUDAExecutionProvider
    providers_auto = resolve_execution_providers("auto")
    assert "CPUExecutionProvider" in providers_auto
    assert isinstance(providers_auto, list)

    providers_gpu = resolve_execution_providers("gpu")
    assert providers_gpu[0] == "CUDAExecutionProvider"
    assert providers_gpu[1] == "CPUExecutionProvider"


def test_resolve_execution_providers_invalid():
    with pytest.raises(ValueError, match="Invalid device"):
        resolve_execution_providers("invalid_device")


def test_get_active_device_name():
    assert get_active_device_name(["CUDAExecutionProvider", "CPUExecutionProvider"]) == "GPU (CUDAExecutionProvider)"
    assert get_active_device_name(["CPUExecutionProvider"]) == "CPU (CPUExecutionProvider)"
    assert get_active_device_name([]) == "Unknown"
