import gc
import os

import torch
import torch.distributed as dist

from ..aife_device import setup_device_for_rank
from ..aife_types import ddp_backend_name
from ..logging_utils import get_logger
from .base import RuntimeWorker
from .context import RuntimeContext

logger = get_logger("aife_py.runtime")


def ddp_process_entrypoint(
    rank: int,
    world_size: int,
    worker_fn: RuntimeWorker,
    device: torch.device,
    dtype: torch.dtype,
    backend: ddp_backend_name,
    worker_fn_kwargs: dict[str, object],
) -> None:
    try:
        _fix_spawn_and_dynamo()

        _setup_ddp(rank, world_size, backend)
        worker_device = setup_device_for_rank(device, rank)

        ctx = RuntimeContext(
            rank=rank,
            world_size=world_size,
            device=worker_device,
            dtype=dtype,
        )

        worker_fn(runtime_context=ctx, **worker_fn_kwargs)

    finally:
        _cleanup_ddp()

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

        logger.info("[process %s] worker function returning", rank + 1)


def _setup_ddp(
    rank: int,
    world_size: int,
    backend: ddp_backend_name,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29500"
    os.environ["USE_LIBUV"] = "0"

    dist.init_process_group(
        backend=backend,
        rank=rank,
        world_size=world_size,
    )


def _cleanup_ddp() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


def _fix_spawn_and_dynamo() -> None:
    import sys

    # Fix stdout/stderr (reticulate + spawn issue)
    if sys.stdout is None:
        sys.stdout = sys.__stdout__
    if sys.stderr is None:
        sys.stderr = sys.__stderr__

    # Suppress torch.compile errors (fallback to eager)
    try:
        import torch._dynamo

        torch._dynamo.config.suppress_errors = (  # pyright: ignore[reportAttributeAccessIssue]
            True
        )
    except ImportError:
        pass
