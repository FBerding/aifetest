from typing import Any, Protocol

from .context import RuntimeContext


class HasDoTraining(Protocol):
    def __call__(
        self,
        *,
        runtime_context: RuntimeContext,
        **kwargs: Any,
    ) -> "HasDoTraining": ...

    def do_training(self) -> Any: ...

    def close(self) -> None: ...  # optional method


def train_worker(
    runtime_context: RuntimeContext,
    trainer_cls: HasDoTraining,
    **trainer_kwargs: object,
) -> None:
    trainer = trainer_cls(
        runtime_context=runtime_context,
        **trainer_kwargs,
    )

    try:
        trainer.do_training()
    finally:
        trainer.close()
