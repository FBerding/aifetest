from dataclasses import dataclass, field
from typing import Any

import torch
from numpy._typing._array_like import NDArray


@dataclass(kw_only=True)
class LoggingSettings:
    filepath: str | None = None
    level: str = "info"
    progress_bar: bool = False
    datasets_verbosity: str = "error"
    transformers_verbosity: str = "error"
    codecarbon_verbosity: str = "error"


@dataclass(kw_only=True)
class BaseTrainConfig:
    features: int
    times: int

    # --- Core training -------------------------------------------------
    epochs: int
    patience: int = 250
    lr_rate: float
    lr_warm_up_ratio: float
    lr_min: float
    optimizer_method: str
    scheduler_type: str

    # --- AMP -----------------------------------------------------------
    use_amp: bool | None = None
    amp_dtype: torch.dtype | None = None

    # --- Paths ---------------------------------------------------------
    filepath: str
    filepath_with_loss: str

    # --- Runtime -------------------------------------------------------
    compile_model: bool = True
    compile_backend: str = "aot_eager"
    compile_mode: str = "default"

    # --- Callbacks -----------------------------------------------------
    use_callback: bool

    # --- Logging -------------------------------------------------------
    trace: bool
    log_dir: str | None
    log_write_interval: int
    log_top_value: int
    log_top_total: int
    log_top_message: str

    logging_settings: LoggingSettings = field(default_factory=LoggingSettings)

    # --- Dasaset -------------------------------------------------------
    drop_last: bool = True


@dataclass(kw_only=True)
class StandardClassifierTrainConfig(BaseTrainConfig):
    final_dim: int
    n_classes: int
    batch_size: int
    loss_cls_fct_name: str
    class_weights: NDArray[Any]


@dataclass(kw_only=True)
class PrototypeClassifierTrainConfig(BaseTrainConfig):
    final_dim: int
    n_classes: int
    Ns: int
    Nq: int
    sampling_separate: bool
    sampling_shuffle: bool
    loss_pt_fct_name: str
    loss_margin: float
    loss_alpha: float


@dataclass(kw_only=True)
class TEFeatureExtractorTrainConfig(BaseTrainConfig):
    batch_size: int
    pad_value: float = 0.0
    fe_loss_type: str = "InfoVAELoss"
    fe_loss_alpha: float = 0.0
    fe_loss_lambda: float = 2.0
