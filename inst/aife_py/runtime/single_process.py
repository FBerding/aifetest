from dataclasses import dataclass

from ..logging_utils import get_logger
from .base import BaseRuntime, RuntimeWorker
from .context import RuntimeContext

logger = get_logger("aife_py.runtime")


@dataclass
class SingleProcessRuntime(BaseRuntime):
    def run(
        self,
        worker_fn: RuntimeWorker,
        **worker_fn_kwargs: object,
    ) -> None:
        logger.info("SingleProcessRuntime")

        ctx = RuntimeContext(
            rank=0,
            world_size=1,
            device=self.device,
            dtype=self.dtype,
        )
        worker_fn(runtime_context=ctx, **worker_fn_kwargs)

        logger.info("SingleProcessRuntime finished")
