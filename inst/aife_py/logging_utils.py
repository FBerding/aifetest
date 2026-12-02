import logging
import os
import sys
import threading
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from types import TracebackType
from typing import Any, ClassVar, Generic, TypeVar

from datasets.utils import logging as ds_logging
from tqdm.auto import tqdm as tqdm_auto
from transformers.utils import logging as hf_logging

T = TypeVar("T")
MessageKey = tuple[str, int, str, str, str]

_lock = threading.Lock()
_default_handler: logging.Handler | None = None
_file_handler: logging.FileHandler | None = None
_progress_bar_enabled = True
_once_seen: set[MessageKey] = set()

LOG_LEVELS = {
    "debug": logging.DEBUG,
    "info": logging.INFO,
    "warning": logging.WARNING,
    "error": logging.ERROR,
    "critical": logging.CRITICAL,
}

DEFAULT_LOG_LEVEL = logging.INFO
DEFAULT_FORMAT = "%(asctime)s | %(levelname)-8s | %(shortname)-22s | %(message)s"
DEFAULT_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


class ShortNameFormatter(logging.Formatter):
    """Formatter that adds a shortened logger name to each record."""

    def format(self, record: logging.LogRecord) -> str:
        parts = record.name.split(".")

        if len(parts) == 1:
            record.shortname = parts[0]
        elif len(parts) == 2:
            record.shortname = f"{parts[0]}.{parts[1]}"
        else:
            record.shortname = f":{parts[-2]}.{parts[-1]}"

        return super().format(record)


class ColoredShortNameFormatter(ShortNameFormatter):
    """Formatter that adds colors based on the log level."""

    # ANSI escape sequences
    _COLORS: ClassVar[dict[int, str]] = {
        logging.DEBUG: "\033[36m",  # cyan
        logging.INFO: "\033[37m",  # white
        logging.WARNING: "\033[33m",  # yellow
        logging.ERROR: "\033[31m",  # red
        logging.CRITICAL: "\033[1;31m",  # bold red
    }
    _RESET = "\033[0m"

    def format(self, record: logging.LogRecord) -> str:
        message = super().format(record)
        color = self._COLORS.get(record.levelno)

        if color is None:
            return message

        return f"{color}{message}{self._RESET}"


class EmptyTqdm(Generic[T]):
    """Dummy tqdm replacement that prints nothing."""

    def __init__(
        self, iterable: Iterable[T] | None = None, *args: object, **kwargs: object
    ) -> None:
        self._iterator = iterable

    def __iter__(self) -> Iterator[T]:
        return iter(self._iterator) if self._iterator is not None else iter(())

    def __enter__(self) -> "EmptyTqdm[T]":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool:
        return False

    def __getattr__(self, name: str) -> Callable[..., None]:
        def empty_fn(*args: object, **kwargs: object) -> None:
            return None

        return empty_fn


class _TqdmWrapper:
    """Wrapper that returns real tqdm or a dummy progress bar."""

    def __call__(
        self, iterable: Iterable[T] | None = None, **kwargs: object
    ) -> Iterable[T]:
        if _progress_bar_enabled:
            return tqdm_auto(  # pyright: ignore[reportCallIssue]
                iterable,  # pyright: ignore[reportArgumentType]
                **kwargs,  # pyright: ignore[reportArgumentType]
            )
        return EmptyTqdm(iterable, **kwargs)

    def set_lock(self, *args: object, **kwargs: object) -> None:
        if _progress_bar_enabled:
            return tqdm_auto.set_lock(*args, **kwargs)
        return None

    def get_lock(self) -> Any | None:
        if _progress_bar_enabled:
            return tqdm_auto.get_lock()  # pyright: ignore[reportUnknownVariableType]
        return None


tqdm = _TqdmWrapper()


def _safe_stderr() -> Any:
    """Return a safe stderr-like stream for environments like reticulate."""
    if getattr(sys, "stderr", None) is not None:
        return sys.stderr
    if getattr(sys, "__stderr__", None) is not None:
        return sys.__stderr__
    return open(os.devnull, "w")


def _get_default_logging_level() -> int:
    """Read the default log level from APP_VERBOSITY if available."""
    env_level = os.getenv("APP_VERBOSITY", "").lower().strip()
    if env_level in LOG_LEVELS:
        return LOG_LEVELS[env_level]
    return DEFAULT_LOG_LEVEL


def _get_library_name() -> str:
    """Return the root logger name for the project."""
    return "aife_py"


def _get_library_root_logger() -> logging.Logger:
    """Return the root logger for the project."""
    return logging.getLogger(_get_library_name())


def _configure_library_root_logger() -> None:
    """Configure the project root logger once."""
    global _default_handler

    with _lock:
        if _default_handler is not None:
            return

        logger = _get_library_root_logger()
        logger.setLevel(_get_default_logging_level())
        logger.propagate = False

        handler = logging.StreamHandler(_safe_stderr())
        handler.setFormatter(
            ColoredShortNameFormatter(
                fmt=DEFAULT_FORMAT,
                datefmt=DEFAULT_DATE_FORMAT,
            )
        )
        handler.setLevel(_get_default_logging_level())
        logger.addHandler(handler)

        _default_handler = handler


def _adjust_dependency_loggers(
    level: str = "info",
    *,
    datasets_verbosity: str | None = None,
    transformers_verbosity: str | None = None,
    codecarbon_verbosity: str | None = None,
) -> None:
    numeric_level = LOG_LEVELS.get(level.lower(), logging.INFO)

    ds_level = LOG_LEVELS.get((datasets_verbosity or level).lower(), numeric_level)
    tf_level = LOG_LEVELS.get((transformers_verbosity or level).lower(), numeric_level)
    cc_level = LOG_LEVELS.get((codecarbon_verbosity or level).lower(), numeric_level)

    # Datasets
    ds_logging.set_verbosity(ds_level)
    for name in ("datasets", "datasets.arrow_dataset", "datasets.builder"):
        _configure_dependency_logger(name, ds_level)

    # Transformers
    hf_logging.disable_default_handler()
    hf_logging.set_verbosity(tf_level)
    for name in ("transformers",):
        _configure_dependency_logger(name, tf_level)

    # CodeCarbon
    for name in (
        "codecarbon",
        "codecarbon.core",
        "codecarbon.emissions_tracker",
        "codecarbon.output",
    ):
        _configure_dependency_logger(name, cc_level)


def _attach_project_handlers(dep_logger: logging.Logger) -> None:
    root_logger = get_logger()

    for handler in root_logger.handlers:
        if handler not in dep_logger.handlers:
            dep_logger.addHandler(handler)


def _configure_dependency_logger(name: str, level: int) -> None:
    dep_logger = logging.getLogger(name)
    dep_logger.handlers.clear()
    dep_logger.setLevel(level)
    dep_logger.disabled = False

    _attach_project_handlers(dep_logger)

    # Handlers are attached directly, so avoid duplicate output via root
    dep_logger.propagate = False


# =========================================
#               Logging API
# =========================================


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a logger. If name is None, return the project root logger."""
    _configure_library_root_logger()

    if name is None:
        name = _get_library_name()

    return logging.getLogger(name)


def get_verbosity() -> int:
    """Return the effective log level of the project root logger."""
    _configure_library_root_logger()
    return _get_library_root_logger().getEffectiveLevel()


def set_verbosity(level: int) -> None:
    """Set the verbosity of the project root logger and default handler."""
    _configure_library_root_logger()
    _get_library_root_logger().setLevel(level)

    if _default_handler is not None:
        _default_handler.setLevel(level)


def set_verbosity_debug() -> None:
    set_verbosity(logging.DEBUG)


def set_verbosity_info() -> None:
    set_verbosity(logging.INFO)


def set_verbosity_warning() -> None:
    set_verbosity(logging.WARNING)


def set_verbosity_error() -> None:
    set_verbosity(logging.ERROR)


def enable_default_handler() -> None:
    """Enable the default handler of the project root logger."""
    _configure_library_root_logger()

    logger = _get_library_root_logger()
    if _default_handler is not None and _default_handler not in logger.handlers:
        logger.addHandler(_default_handler)


def disable_default_handler() -> None:
    """Disable the default handler of the project root logger."""
    _configure_library_root_logger()

    logger = _get_library_root_logger()
    if _default_handler is not None and _default_handler in logger.handlers:
        logger.removeHandler(_default_handler)


def enable_file_handler(log_file: str) -> None:
    """Enable file logging for the project root logger."""
    global _file_handler

    _configure_library_root_logger()
    logger = _get_library_root_logger()

    if _file_handler is None:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)

        handler = logging.FileHandler(
            log_file,
            mode="a",
            encoding="utf-8",
        )
        handler.setLevel(_get_default_logging_level())
        handler.setFormatter(
            ShortNameFormatter(
                fmt=DEFAULT_FORMAT,
                datefmt=DEFAULT_DATE_FORMAT,
            )
        )

        _file_handler = handler

    if _file_handler not in logger.handlers:
        logger.addHandler(_file_handler)


def disable_file_handler() -> None:
    """Disable file logging for the project root logger."""

    _configure_library_root_logger()
    logger = _get_library_root_logger()

    if _file_handler is not None and _file_handler in logger.handlers:
        logger.removeHandler(_file_handler)


def enable_propagation() -> None:
    """Enable propagation to parent loggers."""
    _configure_library_root_logger()
    _get_library_root_logger().propagate = True


def disable_propagation() -> None:
    """Disable propagation to parent loggers."""
    _configure_library_root_logger()
    _get_library_root_logger().propagate = False


def enable_explicit_format(
    fmt: str = DEFAULT_FORMAT,
    datefmt: str = DEFAULT_DATE_FORMAT,
) -> None:
    """Apply explicit formatting to all handlers of the project root logger."""
    _configure_library_root_logger()

    if _default_handler is not None:
        _default_handler.setFormatter(
            ColoredShortNameFormatter(
                fmt=fmt,
                datefmt=datefmt,
            )
        )

    if _file_handler is not None:
        _file_handler.setFormatter(
            ShortNameFormatter(
                fmt=fmt,
                datefmt=datefmt,
            )
        )


def setup_logging(
    level: str = "info",
    *,
    fmt: str = DEFAULT_FORMAT,
    datefmt: str = DEFAULT_DATE_FORMAT,
    capture_warnings: bool = True,
    progress_bar: bool = True,
    logging_filepath: str | None = None,
    datasets_verbosity: str | None = None,
    transformers_verbosity: str | None = None,
    codecarbon_verbosity: str | None = None,
) -> None:
    """Set up project logging, warnings capture, and progress bars."""
    numeric_level = LOG_LEVELS.get(level.lower(), logging.INFO)

    _configure_library_root_logger()
    set_verbosity(numeric_level)
    enable_explicit_format(fmt=fmt, datefmt=datefmt)

    if capture_warnings:
        logging.captureWarnings(True)
        warnings_logger = logging.getLogger("py.warnings")
        warnings_logger.setLevel(numeric_level)

        if (
            _default_handler is not None
            and _default_handler not in warnings_logger.handlers
        ):
            warnings_logger.addHandler(_default_handler)

    # Progress bars
    if progress_bar:
        enable_progress_bar()
    else:
        disable_progress_bar()

    # Logging file
    if logging_filepath is not None:
        enable_file_handler(log_file=logging_filepath)

    # Dependency
    _adjust_dependency_loggers(
        level,
        datasets_verbosity=datasets_verbosity,
        transformers_verbosity=transformers_verbosity,
        codecarbon_verbosity=codecarbon_verbosity,
    )


def log_once(
    logger: logging.Logger, level: int, msg: str, *args: Any, **kwargs: Any
) -> None:
    key: MessageKey = (logger.name, level, msg, repr(args), repr(kwargs))
    if key not in _once_seen:
        _once_seen.add(key)
        logger.log(level, msg, *args, **kwargs)


def info_once(
    logger: logging.Logger, msg: str, *args: object, **kwargs: object
) -> None:
    """Log an info message only once."""
    log_once(logger, logging.INFO, msg, *args, **kwargs)


def warning_once(
    logger: logging.Logger, msg: str, *args: object, **kwargs: object
) -> None:
    """Log a warning message only once."""
    log_once(logger, logging.WARNING, msg, *args, **kwargs)


def is_progress_bar_enabled() -> bool:
    """Return whether progress bars are enabled."""
    return _progress_bar_enabled


def enable_progress_bar() -> None:
    """Enable progress bars globally."""
    global _progress_bar_enabled
    _progress_bar_enabled = True


def disable_progress_bar() -> None:
    """Disable progress bars globally."""
    global _progress_bar_enabled
    _progress_bar_enabled = False
