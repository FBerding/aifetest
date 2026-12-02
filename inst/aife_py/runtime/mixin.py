from dataclasses import dataclass

import torch

from ..aife_device import resolve_device_dtype


@dataclass(kw_only=True)
class DeviceMixin:
    device: torch.device | None = None
    dtype: torch.dtype | None = None

    def __post_init__(self) -> None:
        self.device, self.dtype = resolve_device_dtype(self.device, self.dtype)
