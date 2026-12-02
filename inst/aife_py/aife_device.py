import platform

import torch

from .aife_types import ddp_backend_name, runtime_mode_name


def get_safe_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


def resolve_device(
    device: torch.device | str | None = None,
) -> torch.device:
    if device is None:
        return get_safe_device()

    return torch.device(device)


def setup_device_for_rank(
    device: torch.device,
    rank: int,
) -> torch.device:
    if device.type == "cuda":
        torch.cuda.set_device(rank)

        return torch.device(f"cuda:{rank}")

    return torch.device("cpu")


def get_safe_dtype(
    device: torch.device,
) -> torch.dtype:
    return torch.float


def resolve_dtype(
    device: torch.device,
    dtype: torch.dtype | None = None,
) -> torch.dtype:
    if dtype is None:
        return get_safe_dtype(device)

    return dtype


def resolve_device_dtype(
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> tuple[torch.device, torch.dtype]:
    device = resolve_device(device)
    dtype = resolve_dtype(device, dtype)

    return device, dtype


def get_safe_use_amp(device: torch.device) -> bool:
    return device.type in {"cuda", "cpu"}


def resolve_use_amp(
    device: torch.device,
    use_amp: bool | None = None,
) -> bool:
    if use_amp is None:
        return get_safe_use_amp(device)

    return use_amp


def get_safe_amp_dtype(device: torch.device) -> torch.dtype | None:
    if device.type == "cuda":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16

        return torch.float16

    if device.type == "cpu":
        return torch.bfloat16

    return None


def resolve_amp_dtype(
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
) -> torch.dtype | None:
    if amp_dtype is None:
        return get_safe_amp_dtype(device)

    return amp_dtype


def get_safe_ddp_backend(device: torch.device) -> ddp_backend_name:
    system = platform.system()

    # NCCL is not properly supported on Windows
    if device.type == "cuda" and system != "Windows":
        return "nccl"

    return "gloo"


def resolve_ddp_backend(
    device: torch.device,
    backend: ddp_backend_name | None = None,
) -> ddp_backend_name:
    if backend is None:
        return get_safe_ddp_backend(device)

    return backend


def get_safe_training_mode(
    device: torch.device,
) -> runtime_mode_name:

    if device.type == "cuda":
        return "ddp"

    return "single"


def resolve_training_mode(
    device: torch.device,
    mode: runtime_mode_name | None = None,
) -> runtime_mode_name:
    if mode is None:
        return get_safe_training_mode(device)

    return mode
