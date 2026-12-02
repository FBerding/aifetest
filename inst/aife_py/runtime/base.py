from collections.abc import Callable
from dataclasses import dataclass

from .mixin import DeviceMixin

RuntimeWorker = Callable[..., None]


@dataclass
class BaseRuntime(DeviceMixin):
    def run(self, worker_fn: RuntimeWorker, **worker_fn_kwargs: object) -> None:
        raise NotImplementedError
