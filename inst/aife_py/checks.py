from typing import TypeVar

T = TypeVar("T")


def none_safe(v: T | None) -> T:
    if v is None:
        raise RuntimeError("Variable is not initialized.")
    return v
