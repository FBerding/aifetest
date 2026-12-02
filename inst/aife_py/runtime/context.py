from dataclasses import dataclass

from .mixin import DeviceMixin


@dataclass
class RuntimeContext(DeviceMixin):
    rank: int | None = None
    world_size: int | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.rank is None:
            self.rank = 0
        if self.world_size is None:
            self.world_size = 1

    @property
    def is_main_process(self) -> bool:
        return self.rank == 0

    @property
    def is_distributed(self) -> bool:
        if self.world_size is None:
            return False
        return self.world_size > 1
