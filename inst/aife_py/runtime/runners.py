import torch

from ..aife_types import ddp_backend_name
from .ddp import DDPRuntime
from .single_process import SingleProcessRuntime
from .workers import HasDoTraining, train_worker


def run_training_single(
    *,
    device: torch.device,
    dtype: torch.dtype,
    trainer_cls: HasDoTraining,
    **trainer_kwargs: object,
) -> None:
    runtime = SingleProcessRuntime(
        device=device,
        dtype=dtype,
    )

    runtime.run(
        worker_fn=train_worker,
        trainer_cls=trainer_cls,
        **trainer_kwargs,
    )


def run_training_ddp(
    *,
    backend: ddp_backend_name,
    device: torch.device,
    dtype: torch.dtype,
    trainer_cls: HasDoTraining,
    **trainer_kwargs: object,
) -> None:
    runtime = DDPRuntime(
        backend=backend,
        device=device,
        dtype=dtype,
    )

    runtime.run(
        worker_fn=train_worker,
        trainer_cls=trainer_cls,
        **trainer_kwargs,
    )
