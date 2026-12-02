from dataclasses import dataclass

import torch
import torch.multiprocessing as mp

from ..aife_device import resolve_ddp_backend
from ..aife_types import ddp_backend_name
from ..logging_utils import get_logger
from .base import BaseRuntime, RuntimeWorker
from .ddp_process import ddp_process_entrypoint

logger = get_logger("aife_py.runtime")


@dataclass
class DDPRuntime(BaseRuntime):
    backend: ddp_backend_name | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.device is not None:
            self.backend = resolve_ddp_backend(backend=self.backend, device=self.device)

    def run(
        self,
        worker_fn: RuntimeWorker,
        **worker_fn_kwargs: object,
    ) -> None:
        world_size = self._get_world_size()

        logger.info("DDPRuntime with world_size=%s", world_size)

        try:
            mp.set_start_method("spawn", force=True)

            mp.spawn(
                ddp_process_entrypoint,
                args=(
                    world_size,
                    worker_fn,
                    self.device,
                    self.dtype,
                    self.backend,
                    worker_fn_kwargs,
                ),
                nprocs=world_size,
                join=True,
            )

        except Exception:
            logger.info("DDPRuntime failed with an exception")
            raise

        finally:
            logger.info("DDPRuntime finished")

    def _get_world_size(self):
        if self.device is not None and self.device.type == "cuda":
            return torch.cuda.device_count()

        return 1
