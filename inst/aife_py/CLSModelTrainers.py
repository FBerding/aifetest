import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, cast, override

# import codecarbon
import numpy as np
import torch
from datasets import Dataset
from numpy._typing._array_like import NDArray
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.adam import Adam
from torch.optim.adamw import AdamW
from torch.optim.rmsprop import RMSprop
from torch.optim.sgd import SGD
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torcheval.metrics.functional import multiclass_confusion_matrix

from . import Autoencoder, CLSModels
from .aife_device import resolve_amp_dtype, resolve_use_amp
from .checks import none_safe
from .CLSConfigs import (
    BaseTrainConfig,
    PrototypeClassifierTrainConfig,
    StandardClassifierTrainConfig,
    TEFeatureExtractorTrainConfig,
)
from .CLSDataCollators import DistributedBatchSampler, MetaLernerBatchSampler
from .Logger import LogWriter, ProgressLogger
from .logging_utils import get_logger, setup_logging
from .Losses import feature_extractor_loss, get_loss_cls_fct, get_loss_cls_pt_fct
from .Optimizer import get_lr_scheduler, get_Optimizer
from .runtime.context import RuntimeContext

logger = get_logger("aife_py.trainer")

# =================================================================================================
#                               Models with loss
# =================================================================================================


class BaseModelWithLoss(torch.nn.Module):
    def __init__(self, model: torch.nn.Module, loss_fct: torch.nn.Module) -> None:
        super().__init__()
        self.model = model
        self.loss_fct = loss_fct


# StandardClassifier
class SCModelWithLoss(BaseModelWithLoss):
    def __init__(self, model: torch.nn.Module, loss_fct: torch.nn.Module) -> None:
        super().__init__(model, loss_fct)

    @override
    def forward(
        self,
        static_input: torch.Tensor,
        static_target: torch.Tensor,
        static_sample_weights: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        output = self.model(static_input, prediction_mode=False)
        loss = (
            self.loss_fct(output, static_target) * static_sample_weights.detach()
        ).mean()
        return loss, output


# PrototypeClassifier
class PCModelWithLoss(BaseModelWithLoss):
    def __init__(self, model: torch.nn.Module, loss_fct: torch.nn.Module) -> None:
        super().__init__(model, loss_fct)

    @override
    def forward(
        self,
        static_query_inputs: torch.Tensor,
        static_query_classes: torch.Tensor,
        static_sample_inputs: torch.Tensor,
        static_sample_classes: torch.Tensor,
        static_class_labels: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        outputs = self.model(
            input_q=static_query_inputs,
            classes_q=static_query_classes,
            input_s=static_sample_inputs,
            classes_s=static_sample_classes,
            class_labels=static_class_labels,
            prediction_mode=False,
        )
        loss = self.loss_fct(
            classes_q=outputs[2],
            distance_matrix=outputs[1],
            metric_scale_factor=self.model.get_metric_scale_factor().detach(),  # pyright: ignore[reportCallIssue]
            logits=outputs[0],
        )
        return loss, outputs


# TEFeatureExtractor
class TEFEModelWithLoss(BaseModelWithLoss):
    def __init__(self, model: torch.nn.Module, loss_fct: torch.nn.Module) -> None:
        super().__init__(model, loss_fct)
        self.epoch = 0
        self.epochs = 1

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def set_total_epochs(self, epochs: int) -> None:
        self.epochs = max(1, int(epochs))

    @override
    def forward(
        self,
        static_input: torch.Tensor,
        static_target: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[Any, ...], list[torch.Tensor]]:
        output = self.model(static_input, encoder_mode=False)
        predictions, latent_space, mu, log_var, mask, mask_latent = output
        beta = max(0.0, min(self.epoch / self.epochs, 1.0))
        loss, diagnostic = self.loss_fct(
            predictions, static_target, latent_space, mu, log_var, mask, mask_latent, beta=beta
        )
        return loss, output, diagnostic


# =================================================================================================
#                               Models' Trainers
# =================================================================================================


class ModelTrainerBase(ABC):
    datasets: dict[str, Dataset]
    dataset_loaders: dict[str, DataLoader[Any]]

    model: torch.nn.Module
    model_with_loss: BaseModelWithLoss
    trainer_model: BaseModelWithLoss
    optimizer: torch.optim.Optimizer
    loss_fct: torch.nn.Module
    scheduler: torch.optim.lr_scheduler.LRScheduler | None

    # Logging
    progress_logger: ProgressLogger
    log_writer: LogWriter

    # AMP / mixed precision settings (initialized in _setup_amp)
    scaler: torch.amp.GradScaler

    elc = 0
    metric_storage: dict[str, Any]

    def __init__(
        self,
        runtime_context: RuntimeContext,
        config: BaseTrainConfig,
        tokenized_dataset_dir: str,
        model_args: dict[str, Any],
        metric_storage_path: str,
    ):
        self.runtime = runtime_context
        self.config = config

        self.safe_device = none_safe(self.runtime.device)
        self.safe_dtype = none_safe(self.runtime.dtype)
        self.safe_rank = none_safe(self.runtime.rank)
        self.safe_world_size = none_safe(self.runtime.world_size)

        self.use_ddp = (
            self.runtime.world_size is not None and self.runtime.world_size > 1
        )

        self.safe_use_amp = resolve_use_amp(self.safe_device, self.config.use_amp)
        self.safe_amp_dtype = resolve_amp_dtype(self.safe_device, self.config.amp_dtype)

        self.tokenized_dataset_dir = tokenized_dataset_dir
        self.model_args = model_args
        self.pin_memory = self.safe_device.type == "cuda"

        self.metric_storage_path = metric_storage_path

        if config.logging_settings.filepath is None and self.use_ddp:
            config.logging_settings.filepath = Path("./logging_ddp/main.log")

        setup_logging(
            level=config.logging_settings.level,
            progress_bar=(
                config.logging_settings.progress_bar
                if self.runtime.is_main_process
                else False
            ),
            logging_filepath=config.logging_settings.filepath,
            datasets_verbosity=config.logging_settings.datasets_verbosity,
            transformers_verbosity=config.logging_settings.transformers_verbosity,
            codecarbon_verbosity=config.logging_settings.codecarbon_verbosity,
        )

    def get_origin_model(self, model: torch.nn.Module) -> torch.nn.Module:
        origin_model = (
            cast(torch.nn.Module, model.module) if isinstance(model, DDP) else model
        )

        # if model is compiled
        if isinstance(
            origin_model,
            torch._dynamo.eval_frame.OptimizedModule,  # pyright: ignore[reportPrivateUsage]
        ):
            origin_model = origin_model._orig_mod  # pyright: ignore[reportPrivateUsage]

        return origin_model

    def get_learning_rates(self) -> NDArray[Any]:
        learning_rates = []
        for i in range(3, 8):
            if i == 0:
                # tmp_range=range(0,3)
                tmp_range = [1, 3]
            else:
                tmp_range = [3, 1]
            for j in tmp_range:
                base = (j + 1) / 4
                learning_rates.append(base / (10**i))
        return np.array(learning_rates)

    def get_classifier_model_class(self, class_name: str):
        for module in (CLSModels, Autoencoder):
            model_class = getattr(module, class_name, None)

            if model_class is not None:
                return model_class

            # Handle PyTorch parametrized classes
            if class_name.startswith("Parametrized"):
                original_class_name = class_name.removeprefix("Parametrized")
                model_class = getattr(module, original_class_name, None)

                if model_class is not None:
                    return model_class

        raise LookupError(f"Model class '{class_name}' not found")

    @abstractmethod
    def build_dataloaders(self) -> dict[str, DataLoader[Any]]:
        raise NotImplementedError

    @abstractmethod
    def build_loss(self) -> torch.nn.Module:
        raise NotImplementedError

    @abstractmethod
    def build_model_with_loss(self) -> BaseModelWithLoss:
        raise NotImplementedError

    @abstractmethod
    def create_static_container(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def create_metric_container(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def run_epoch(
        self,
        cblock: str,
        epoch: int,
        dataloader: DataLoader[Any],
    ) -> dict[str, torch.Tensor]:
        raise NotImplementedError

    @abstractmethod
    def run_epochs(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def check_convergence(
        self, train_results: dict[str, torch.Tensor], epoch: int
    ) -> bool:
        raise NotImplementedError

    @staticmethod
    def create_metric_storage(
        metric_names: list[str],
        epochs: int,
        inc_test: bool,
    ) -> dict[str, Any]:
        count = 3 if inc_test else 2

        storage: dict[str, Any] = {
            name: np.full((count, epochs), -100.0) for name in metric_names
        }
        storage["checkpoints"] = np.zeros(epochs)
        storage["final_epoch"] = np.zeros(1, dtype=np.int64)

        return storage

    @staticmethod
    def add_metrics(
        metrics: dict[str, Any],
        storage: dict[str, Any],
        cblock: str,
        epoch: int,
    ) -> None:
        indices = {"train": 0, "val": 1, "test": 2}

        if cblock not in indices:
            raise ValueError(f"Unknown metric block: {cblock!r}")

        idx = indices[cblock]

        for key, value in metrics.items():
            storage[key][idx, epoch] = (
                value.item() if isinstance(value, torch.Tensor) else float(value)
            )

    @staticmethod
    def save_metric_storage(
        metric_storage: dict[str, Any],
        path: str | Path,
        is_main_rank: bool = True,
    ) -> None:
        if is_main_rank:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)

            np.savez_compressed(path, **metric_storage)

    @staticmethod
    def load_metric_storage(
        path: str | Path,
    ) -> dict[str, np.ndarray]:

        with np.load(path, allow_pickle=False) as data:
            return {key: data[key] for key in data.files}

    def build_model(self) -> torch.nn.Module:
        model_class_definition = self.get_classifier_model_class(
            self.model_args["model_class_name"]
        )
        model_config = self.model_args["model_config"]
        model_weights_path = self.model_args["model_weights_path"]

        model = model_class_definition(**model_config)
        model.load_state_dict(torch.load(model_weights_path, weights_only=True))

        return model

    def build_sampler(self, dataset: Dataset, shuffle: bool = False):
        sampler = None
        if self.use_ddp:
            return DistributedSampler[Any](
                dataset,  # pyright: ignore[reportArgumentType]
                num_replicas=self.safe_world_size,
                rank=self.safe_rank,
                shuffle=shuffle,
                seed=0,
                drop_last=self.config.drop_last,
            )
        return sampler

    def prepare_logger(self) -> None:
        self.progress_logger = ProgressLogger()
        self.progress_logger.set_start_time()

        total_steps = 0
        for split_ds in self.dataset_loaders.values():
            total_steps += len(split_ds)

        log_file = None
        log_file_loss = None

        if self.config.log_dir is not None:
            log_file = self.config.log_dir + "/aifeducation_state.log"
            log_file_loss = self.config.log_dir + "/aifeducation_loss.log"

        self.logger_writer = LogWriter(
            log_file=log_file,
            log_file_loss=log_file_loss,
            value_top=self.config.log_top_value,
            value_middle=0,
            value_bottom=0,
            total_top=self.config.log_top_total,
            total_middle=self.config.epochs,
            total_bottom=total_steps,
            message_top=self.config.log_top_message,
            message_middle="Epoch",
            message_bottom="Steps",
            last_log=None,
            write_interval=self.config.log_write_interval,
        )

    def build_optimizer(self, model: torch.nn.Module) -> Adam | RMSprop | AdamW | SGD:
        # Create optimizer
        return get_Optimizer(
            self.config.optimizer_method,
            params=model.parameters(),
            lr_rate=self.config.lr_rate,
        )

    def load_datasets(self):
        datasets: dict[str, Dataset] = {}

        for split in ("train", "val", "test"):
            dataset_path = Path(self.tokenized_dataset_dir) / f"{split}_dataset"

            if dataset_path.exists():
                datasets[split] = Dataset.load_from_disk(str(dataset_path))

        if "train" not in datasets:
            raise ValueError("Required train dataset was not loaded.")

        return datasets

    def create_ModelWithLoss(self) -> None:
        self.model = self.build_model().to(self.safe_device)
        # self.model = self._wrap_model(self.model)
        self.loss_fct = self.build_loss().to(self.safe_device)

        self.model_with_loss = self.build_model_with_loss().to(self.safe_device)

    def prepare_ModelWithLoss(self) -> None:
        self.trainer_model = self._wrap_model(
            self._maybe_compile(
                self.model_with_loss  # pyright: ignore[reportAttributeAccessIssue]
            )
        )

    def adjust_dataloader_parameters(self) -> None:
        self.config.batch_size = self.adjust_batch_size(
            dataset_sizes={
                name: len(dataset)
                for name, dataset in self.tokenized_dataset_splits.items()
            },
            batch_size=self.config.batch_size,
            sampler_drop_last=self.config.drop_last,
        )

    def prepare_dataloader(self) -> None:
        self.tokenized_dataset_splits = self.load_datasets()
        self.adjust_dataloader_parameters()
        self.dataset_loaders = self.build_dataloaders()
        self.validate_dataloaders()

    def create_optimizer_scaler_scheduler(self) -> None:
        self.optimizer = self.build_optimizer(self.model)
        self.scheduler = self._build_scheduler()
        self._setup_amp()

    def prepare_process(self) -> None:
        self.log(
            "[process %s/%s] Started (PID: %s)",
            self.safe_rank + 1,
            self.safe_world_size,
            os.getpid(),
        )
        self.log(
            "Device: %s, CUDA available: %s, CUDA count: %s",
            self.safe_device,
            torch.cuda.is_available(),
            torch.cuda.device_count(),
            main_only=True,
        )

        if self.safe_device.type == "cuda":
            torch.cuda.empty_cache()
            torch.set_float32_matmul_precision("high")

    def adjust_batch_size(
        self,
        dataset_sizes: dict[str, int],
        batch_size: int,
        sampler_drop_last: bool = False,
    ) -> int:
        world_size = self.safe_world_size

        samples_per_rank = {
            name: (
                size // world_size
                if sampler_drop_last
                else (size + world_size - 1) // world_size
            )
            for name, size in dataset_sizes.items()
        }

        max_batch_size = min(samples_per_rank.values())

        if max_batch_size < 1:
            raise ValueError(
                "At least one dataset split has no samples per rank. Try using no DDP."
                f"Samples per pank: {samples_per_rank}."
            )

        adjusted_batch_size = min(batch_size, max_batch_size)

        if adjusted_batch_size != batch_size:
            logger.warning(
                "Batch size adjusted from %s to %s to prevent empty dataloaders. "
                "World size = %s. Samples per rank = %s. ",
                batch_size,
                adjusted_batch_size,
                world_size,
                samples_per_rank,
            )

        return adjusted_batch_size

    def validate_dataloaders(self) -> None:
        for split_name, dataloader in self.dataset_loaders.items():
            if len(dataloader) == 0:
                raise ValueError(
                    f"DataLoader for split '{split_name}' is empty. "
                    f"Dataset size: {len(dataloader.dataset)}, "
                    f"Sampler size: {len(dataloader.sampler)}, "
                    f"Batch size: {dataloader.batch_size}, "
                    f"World size: {self.safe_world_size}, "
                    f"Drop last: {dataloader.drop_last}."
                )

    def barrier(self) -> None:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            dist.barrier()

    def save_trainer_model(self) -> None:
        if self.runtime.is_main_process:
            trainer_model_origin = self.get_origin_model(self.trainer_model)

            torch.save(
                trainer_model_origin.model.state_dict(),
                self.config.filepath,
            )

    def print_final_performance(self) -> None:
        pass

    def close(self) -> None:
        pass

    def log(
        self,
        msg: str,
        *args: Any,
        main_only: bool = False,
    ) -> None:
        if main_only and not self.runtime.is_main_process:
            return

        if self.config.trace:
            if args:
                msg = msg % args

            logger.info(msg)

    def prepare_epoch(self, epoch: int) -> None:
        for loader in self.dataset_loaders.values():
            batch_sampler = getattr(loader, "batch_sampler", None)
            sampler = getattr(loader, "sampler", None)

            if hasattr(batch_sampler, "set_epoch"):
                batch_sampler.set_epoch(epoch)
            elif hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)

    def do_training(self):
        # 0. Prepare Process (Single/DDP Runtime)
        self.prepare_process()
        # 1. Prepare Model
        self.create_ModelWithLoss()
        self.prepare_ModelWithLoss()
        # 2. Prepare Datasloader
        self.prepare_dataloader()
        # 3. Create Optimizer, Scheduler, and Scaler for AMP
        self.create_optimizer_scaler_scheduler()
        # 4. Create static objects for faster compilation
        self.create_static_container()
        # 5. Create objects for storing learning history
        self.create_metric_container()
        # 6. Prepare Logger
        self.prepare_logger()
        # 8. Run Epochs
        self.run_epochs()
        # 9. Finalize
        self.print_final_performance()

        if self.config.use_callback:
            self.barrier()

            state_dict = torch.load(self.config.filepath, weights_only=True)
            self.model.load_state_dict(state_dict)

        self.save_metric_storage(
            self.metric_storage,
            self.metric_storage_path,
            self.runtime.is_main_process,
        )

    def calc_lr_rate(self, epochs: int):
        # 1. Set learning rates
        learning_rates = self.get_learning_rates()
        # 2. Create Model
        self.create_ModelWithLoss()

        # 3. Save weights
        torch.save(self.model_with_loss.state_dict(), self.config.filepath_with_loss)
        torch.save(self.model_with_loss.model.state_dict(), self.config.filepath)

        # 4. Deactive scheduler
        self.config.scheduler_type = "None"
        trace = self.config.trace
        self.config.trace = 0
        # 5. Set epoochs
        self.config.epochs = epochs
        # 6. prepare container for results
        results = np.zeros([len(learning_rates), 3])
        # 7. Calculate metrics
        progress_logger = ProgressLogger()
        progress_logger.set_start_time()
        for epoch, lr_rate in enumerate(learning_rates):
            # 1.Reset weights
            self.model_with_loss.load_state_dict(
                torch.load(self.config.filepath_with_loss, weights_only=True)
            )
            # 2. Set learning rate
            self.config.lr_rate = lr_rate
            # 3. Prepare Model
            self.prepare_ModelWithLoss()
            # 4. Prepare Datasloader
            self.prepare_dataloader()
            # 5. Create Optimizer, Scheduler, and Scaler for AMP
            self.create_optimizer_scaler_scheduler()
            # 6. Create static objects for faster compilation
            self.create_static_container()
            # 7. Create objects for storing learning history
            self.create_metric_container()
            # 8. Prepare Logger
            self.prepare_logger()
            # 9. Run Epochs
            self.run_epochs()
            # 10. Save results for loss
            results[epoch, 0] = lr_rate
            results[epoch, 1] = self.metric_storage["loss"][0][0]
            results[epoch, 2] = self.metric_storage["loss"][0][epochs - 1]
            progress_logger.print_progress(
                trace=trace, epoch=epoch, epochs=len(learning_rates)
            )
        return results

    def _wrap_model(self, model: torch.nn.Module) -> torch.nn.Module:
        wrapped_model = model
        if self.runtime.is_distributed:
            wrapped_model = DDP(
                model,
                device_ids=(
                    [self.safe_rank] if self.safe_device.type == "cuda" else None
                ),
                static_graph=True,
            )
        return wrapped_model

    def _maybe_compile(self, model: torch.nn.Module) -> torch.nn.Module:
        self.log("Compile model=%s", self.config.compile_model, main_only=True)

        if self.config.compile_model:
            self.log("Compile mode=%r", self.config.compile_mode, main_only=True)
            self.log("Compile backend=%r", self.config.compile_backend, main_only=True)

        if self.config.compile_model and hasattr(model, "compile"):
            model.compile(
                mode=self.config.compile_mode,
                backend=self.config.compile_backend,
                fullgraph=self.use_ddp,
                dynamic=False,
            )

        return model

    def _build_scheduler(self):
        # Create scheduler
        return get_lr_scheduler(
            optimizer=self.optimizer,
            scheduler_type=self.config.scheduler_type,
            lr_warm_up_ratio=self.config.lr_warm_up_ratio,
            total_epochs=self.config.epochs,
            batches_per_epoch=len(self.dataset_loaders["train"]),
            max_lr=self.config.lr_rate,
            min_lr=self.config.lr_min,
        )

    def _setup_amp(self) -> None:
        # Automatic mixed precision ------------------------
        enable_scaler = (
            (self.safe_use_amp or False)
            and self.safe_device.type == "cuda"
            and self.safe_amp_dtype == torch.float16
        )

        if self.safe_use_amp:
            self.log(
                "[process %s] AMP is enabled. Using dtype=%s for autocast. "
                "GradScaler enabled=%s.",
                self.safe_rank + 1,
                self.safe_amp_dtype,
                enable_scaler,
            )
        else:
            self.log(
                "[process %s] AMP is disabled. Training will run in full precision (float32).",
                self.safe_rank + 1,
            )

        self.scaler = torch.amp.GradScaler(enabled=enable_scaler)


class ClassifierTrainerBase(ModelTrainerBase):
    # mectric container
    best_bacc: torch.Tensor
    best_acc: torch.Tensor
    best_val_loss: torch.Tensor
    best_val_avg_iota: torch.Tensor

    def __init__(
        self,
        runtime_context: RuntimeContext,
        config: BaseTrainConfig,
        **kwargs: Any,
    ):
        super().__init__(
            runtime_context=runtime_context,
            config=config,
            **kwargs,
        )

    @override
    def create_metric_container(self) -> None:
        # Init checkpoint values
        self.best_bacc = torch.tensor(
            float("-inf"), device=self.safe_device, dtype=self.safe_dtype
        )
        self.best_acc = torch.tensor(
            float("-inf"), device=self.safe_device, dtype=self.safe_dtype
        )
        self.best_val_loss = torch.tensor(
            float("-inf"), device=self.safe_device, dtype=self.safe_dtype
        )
        self.best_val_avg_iota = torch.tensor(
            float("-inf"), device=self.safe_device, dtype=self.safe_dtype
        )

        # Numpys for Saving Training History
        self.metric_storage = self.create_metric_storage(
            metric_names=[
                "loss",
                "accuracy",
                "balanced_accuracy",
                "avg_iota",
                "s_avg_iota",
            ],
            epochs=self.config.epochs,
            inc_test="test" in self.tokenized_dataset_splits,
        )

    def create_p_confusion_matrix(
        self,
        prob: torch.Tensor,
        label_idx: torch.Tensor,
        num_classes: int,
    ):
        with torch.no_grad():
            one_hot = torch.nn.functional.one_hot(
                label_idx,
                num_classes=num_classes,
            )  # B,T
            one_hot = one_hot.unsqueeze(dim=2)  # B,T,1
            one_hot = one_hot.expand((-1, -1, one_hot.size(1)))  # B,T,A

            prob_exp = prob.unsqueeze(dim=1)  # B,1,A
        return (one_hot * prob_exp).sum(dim=0)

    def calc_cls_performance_measures(
        self,
        confusion_matrix: torch.Tensor,
        prob_confusion_matrix: torch.Tensor,
        n_classes: int,
    ) -> dict[str, torch.Tensor]:
        with torch.no_grad():
            diagonal = torch.diagonal(confusion_matrix)  # (n_classes)
            total_sum = confusion_matrix.sum()  # ()
            true_classes = confusion_matrix.sum(dim=1)  # (n_classes)
            col_sum = confusion_matrix.sum(dim=0)  # (n_classes)

            acc = diagonal.sum() / total_sum
            bacc = (diagonal / true_classes).sum() / n_classes
            avg_iota = diagonal / (col_sum + true_classes - diagonal)
            avg_iota = avg_iota.sum() / n_classes

            diagonal_p = torch.diagonal(prob_confusion_matrix)  # (n_classes)
            true_classes_p = prob_confusion_matrix.sum(dim=1)  # (n_classes)
            col_sum_p = prob_confusion_matrix.sum(dim=0)  # (n_classes)

            avg_iota_p = diagonal_p / (col_sum_p + true_classes_p - diagonal_p)
            avg_iota_p = avg_iota_p.sum() / n_classes

        return {
            "accuracy": acc,
            "balanced_accuracy": bacc,
            "avg_iota": avg_iota,
            "s_avg_iota": avg_iota_p,
        }

    def check_and_set_checkpoints_cls(
        self,
        epoch: int,
        acc_val: torch.Tensor,
        bacc_val: torch.Tensor,
        avg_iota_val: torch.Tensor,
        val_loss: torch.Tensor,
    ) -> None:
        if self.config.use_callback and (
            (avg_iota_val > self.best_val_avg_iota)
            or (avg_iota_val == self.best_val_avg_iota and acc_val > self.best_acc)
            or (
                avg_iota_val == self.best_val_avg_iota
                and acc_val == self.best_acc
                and val_loss < self.best_val_loss
            )
        ):
            self.save_trainer_model()

            self.best_bacc = bacc_val
            self.best_val_avg_iota = avg_iota_val
            self.best_acc = acc_val
            self.best_val_loss = val_loss
            self.metric_storage["checkpoints"][epoch] = 1
            self.elc = epoch + 1

    @override
    def print_final_performance(self):
        self.progress_logger.print_final_performance(
            trace=self.config.trace,
            metric_storage=self.metric_storage,
            elc=self.elc,
        )

    @override
    def run_epochs(self) -> None:
        tmp_epoch = 0
        for epoch in range(self.config.epochs):
            self.prepare_epoch(epoch)

            result_dict: dict[str, dict[str, torch.Tensor]] = {}
            for split_name, split_ds in self.dataset_loaders.items():
                result_dict[split_name] = self.run_epoch(
                    cblock=split_name, epoch=epoch, dataloader=split_ds
                )

            # Update logger
            self.logger_writer.reset_value(level="bottom")
            self.logger_writer.inc_value(level="middle")
            tmp_epoch = epoch + 1
            if "val" in result_dict:
                val_results = result_dict["val"]
                # Callback-------------------------------------------------------------------
                self.check_and_set_checkpoints_cls(
                    epoch=epoch,
                    acc_val=val_results["accuracy"],
                    bacc_val=val_results["balanced_accuracy"],
                    avg_iota_val=val_results["s_avg_iota"],
                    val_loss=val_results["loss"],
                )
                # Trace---------------------------------------------------------------------
                self.progress_logger.print_epoch_results(
                    trace=self.config.trace,
                    loss_only=False,
                    metric_storage=self.metric_storage,
                    epoch=epoch,
                    epochs=self.config.epochs,
                    total_steps=len(self.dataset_loaders["train"]),
                    metric_criterion="s_avg_iota",
                    best_metric=self.best_val_avg_iota,
                    best_loss=self.best_val_loss,
                    elc=self.elc,
                )
                # Stop early on convergence or patience expiry
                if self.check_convergence(result_dict["train"], epoch):
                    self.metric_storage["final_epoch"][0] = tmp_epoch
                    break
        self.metric_storage["final_epoch"][0] = tmp_epoch

    @override
    def check_convergence(
        self, train_results: dict[str, torch.Tensor], epoch: int
    ) -> bool:
        converged = (
            train_results["loss"] < 1e-3 and train_results["s_avg_iota"] >= 0.98
        )
        patience_exceeded = (
            epoch > self.elc + self.config.patience
            and epoch
            > self.config.lr_warm_up_ratio * self.config.epochs + self.config.patience
        )
        if converged or patience_exceeded:
            self.log("\n")
            return True
        return False


class StandardClassifierTrainer(ClassifierTrainerBase):
    # static container
    static_input: torch.Tensor
    static_label: torch.Tensor
    static_sample_weights: torch.Tensor

    def __init__(
        self,
        runtime_context: RuntimeContext,
        config: StandardClassifierTrainConfig,
        **kwargs: Any,
    ):
        super().__init__(
            runtime_context=runtime_context,
            config=config,
            **kwargs,
        )
        self.config = config

    @override
    def build_loss(self) -> torch.nn.Module:
        return get_loss_cls_fct(
            name=self.config.loss_cls_fct_name,
            class_weights=torch.from_numpy(np.array(self.config.class_weights)),
        )

    @override
    def build_dataloaders(self):
        out: dict[str, DataLoader[Any]] = {}

        for split_name, split_ds in self.tokenized_dataset_splits.items():
            sampler = self.build_sampler(split_ds, shuffle=True)

            out[split_name] = DataLoader[Any](
                dataset=split_ds,  # pyright: ignore[reportArgumentType]
                batch_size=self.config.batch_size,
                pin_memory=self.pin_memory,
                drop_last=self.config.drop_last,
                num_workers=0,
                sampler=sampler,
                shuffle=not sampler,
            )
        return out

    @override
    def build_model_with_loss(self) -> BaseModelWithLoss:
        return SCModelWithLoss(model=self.model, loss_fct=self.loss_fct)

    @override
    def create_static_container(self) -> None:
        self.static_input = torch.randn(
            (self.config.batch_size, self.config.times, self.config.features),
            device=self.safe_device,
            dtype=self.safe_dtype,
        )
        self.static_label = torch.randn(
            (self.config.batch_size, self.config.n_classes),
            device=self.safe_device,
            dtype=self.safe_dtype,
        )
        self.static_sample_weights = torch.ones(
            (self.config.batch_size, 1),
            device=self.safe_device,
            dtype=self.safe_dtype,
        )

    @override
    def run_epoch(
        self,
        cblock: str,
        epoch: int,
        dataloader: DataLoader[Any],
    ) -> dict[str, torch.Tensor]:
        # Init Metrics
        total_loss = torch.tensor(0.0, device=self.safe_device, dtype=self.safe_dtype)
        confusion_matrix = torch.zeros(
            size=(self.config.n_classes, self.config.n_classes),
            device=self.safe_device,
            dtype=self.safe_dtype,
        )
        prob_confusion_matrix = torch.zeros(
            size=(self.config.n_classes, self.config.n_classes),
            device=self.safe_device,
            dtype=self.safe_dtype,
        )

        is_train = cblock == "train"

        # Set state of the model
        self.trainer_model.train() if is_train else self.trainer_model.eval()
        ctx = (  # pyright: ignore[reportUnknownVariableType]
            torch.enable_grad() if is_train else torch.inference_mode()
        )

        # Run Batches
        with ctx:
            for batch in dataloader:
                if is_train:
                    self.optimizer.zero_grad(set_to_none=True)

                # Prepare Data
                self.static_input.copy_(batch["input"], non_blocking=True)
                self.static_label.copy_(batch["labels"], non_blocking=True)
                # If in batch.keys load the weights if not use the standard weights which
                # are one for every case
                if "sample_weights" in batch:
                    sample_weights = batch["sample_weights"]
                    sample_weights = torch.reshape(
                        input=sample_weights, shape=(sample_weights.size(dim=0), 1)
                    )
                    self.static_sample_weights.copy_(sample_weights, non_blocking=True)

                # Forward
                with torch.autocast(
                    device_type=self.safe_device.type,
                    dtype=self.safe_amp_dtype,
                    enabled=self.safe_use_amp or False,
                ):
                    loss, output = self.trainer_model(
                        static_input=self.static_input,
                        static_target=self.static_label,
                        static_sample_weights=self.static_sample_weights,
                    )

                # Backward
                if is_train:
                    self.scaler.scale(loss).backward()

                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        max_norm=1.0,
                        foreach=True,
                    )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()

                    if self.scheduler is not None:
                        self.scheduler.step()

                # Calculate CLS Statistics
                loss = loss.detach()

                if not torch.isfinite(loss):
                    raise ValueError("Non-finite loss detected: %s", loss.item())

                output = output.detach()
                total_loss += loss
                label_idx = self.static_label.max(dim=1).indices

                confusion_matrix += multiclass_confusion_matrix(
                    input=output,
                    target=label_idx,
                    num_classes=self.config.n_classes,
                    normalize=None,
                )
                prob_confusion_matrix += self.create_p_confusion_matrix(
                    torch.nn.Softmax(dim=1)(output),
                    label_idx=label_idx,
                    num_classes=self.config.n_classes,
                )

            # Update log file
            self.logger_writer.inc_value("bottom")
            self.logger_writer.write_log()
            self.logger_writer.write_history_log(self.metric_storage["loss"])

        # Calc final metrics for epoch
        results = self.calc_cls_performance_measures(
            confusion_matrix=confusion_matrix,
            prob_confusion_matrix=prob_confusion_matrix,
            n_classes=self.config.n_classes,
        )
        results.update({"loss": total_loss / len(dataloader)})

        # Save metrics
        self.add_metrics(
            metrics=results, storage=self.metric_storage, cblock=cblock, epoch=epoch
        )
        return results


class PrototypeClassifierTrainer(ClassifierTrainerBase):
    # static container
    static_sample_inputs: torch.Tensor
    static_query_inputs: torch.Tensor
    static_sample_classes: torch.Tensor
    static_query_classes: torch.Tensor
    static_class_labels: torch.Tensor
    static_input: torch.Tensor
    static_label: torch.Tensor

    def __init__(
        self,
        runtime_context: RuntimeContext,
        config: PrototypeClassifierTrainConfig,
        **kwargs: Any,
    ):
        super().__init__(
            runtime_context=runtime_context,
            config=config,
            **kwargs,
        )
        self.config = config

    @override
    def build_loss(self) -> torch.nn.Module:
        return get_loss_cls_pt_fct(
            name=self.config.loss_pt_fct_name,
            margin=self.config.loss_margin,
            alpha=self.config.loss_alpha,
        )

    def build_batch_sampler(self, dataset: Dataset):
        targets = dataset["labels"][range(len(dataset))]

        batch_sampler: MetaLernerBatchSampler = MetaLernerBatchSampler(
            targets=targets,
            Ns=self.config.Ns,
            Nq=self.config.Nq,
            separate=self.config.sampling_separate,
            shuffle=self.config.sampling_shuffle,
            seed=0,
        )

        if self.use_ddp:
            return DistributedBatchSampler(
                batch_sampler=batch_sampler,
                rank=self.safe_rank,
                world_size=self.safe_world_size,
                drop_last=self.config.drop_last,
            )
        return batch_sampler

    @staticmethod
    def calculate_meta_batches(
        cases_per_class: list[int],
        Ns: int,
        Nq: int,
        separate: bool,
    ) -> int:
        if Ns < 1 or Nq < 1:
            raise ValueError(
                f"Ns and Nq must be positive integers. " f"Got Ns={Ns}, Nq={Nq}."
            )

        if not cases_per_class:
            raise ValueError("No classes found.")

        if not separate:
            return min(n_cases // (Ns + Nq) for n_cases in cases_per_class)

        batches_per_class: list[int] = []

        for n_cases in cases_per_class:
            n_sample = round(Ns / (Ns + Nq) * n_cases)
            n_sample = max(1, min(n_sample, n_cases - 1))
            n_query = n_cases - n_sample

            batches_per_class.append(min(n_sample // Ns, n_query // Nq))

        return min(batches_per_class)

    def adjust_meta_batch_sizes(
        self,
        cases_per_class: list[int],
        dataset_sizes: dict[str, int],
        Ns: int,
        Nq: int,
        separate: bool,
        sampler_drop_last: bool,
    ) -> tuple[int, int]:
        for name, size in dataset_sizes.items():
            if size < 1:
                raise ValueError(f"Dataset '{name}' is empty.")

        min_train_batches = self.safe_world_size

        def is_valid(ns: int, nq: int) -> bool:
            # Training
            train_batches = self.calculate_meta_batches(
                cases_per_class=cases_per_class,
                Ns=ns,
                Nq=nq,
                separate=separate,
            )

            if train_batches < min_train_batches:
                return False

            # Validation / Test
            if sampler_drop_last:
                for name, size in dataset_sizes.items():
                    if name == "train":
                        continue

                    cases_per_rank = size // self.safe_world_size

                    if ns + nq > cases_per_rank:
                        return False

            return True

        # No adjustment required
        if is_valid(Ns, Nq):
            return Ns, Nq

        original_ratio = Ns / (Ns + Nq)

        # Find valid combinations
        candidates = [
            (ns, nq)
            for ns in range(1, Ns + 1)
            for nq in range(1, Nq + 1)
            if is_valid(ns, nq)
        ]

        if not candidates:
            raise ValueError(
                "Cannot find valid Ns and Nq values. "
                f"Ns={Ns}, Nq={Nq}, "
                f"World size={self.safe_world_size}, "
                f"Drop last={sampler_drop_last}, "
                f"Cases per class={cases_per_class}, "
                f"Dataset sizes={dataset_sizes}."
            )
        # pair is (Ns, Nq)
        # primary criterion: maximize Ns + Nq
        # secondary criterion: minimize deviation from the original ratio
        return max(
            candidates,
            key=lambda pair: (
                sum(pair),
                -abs(pair[0] / sum(pair) - original_ratio),
            ),
        )

    @override
    def adjust_dataloader_parameters(self) -> None:
        train_ds = self.tokenized_dataset_splits["train"]

        targets = train_ds["labels"][range(len(train_ds))]

        _, counts = torch.unique(
            targets,
            return_counts=True,
        )

        cases_per_class = counts.tolist()

        old_Ns = self.config.Ns
        old_Nq = self.config.Nq

        new_Ns, new_Nq = self.adjust_meta_batch_sizes(
            cases_per_class=cases_per_class,
            dataset_sizes={
                name: len(dataset)
                for name, dataset in self.tokenized_dataset_splits.items()
            },
            Ns=old_Ns,
            Nq=old_Nq,
            separate=self.config.sampling_separate,
            sampler_drop_last=self.config.drop_last,
        )

        self.config.Ns = new_Ns
        self.config.Nq = new_Nq

        if (old_Ns, old_Nq) != (new_Ns, new_Nq):
            self.log(
                "Meta-learning batch parameters adjusted: " "Ns=%d -> %d, Nq=%d -> %d.",
                old_Ns,
                new_Ns,
                old_Nq,
                new_Nq,
                main_only=True,
            )

    @override
    def build_dataloaders(self):
        out: dict[str, DataLoader[Any]] = {}

        train_ds: Dataset = self.tokenized_dataset_splits["train"]
        train_sampler = self.build_batch_sampler(train_ds)

        out["train"] = DataLoader[Any](
            train_ds,  # pyright: ignore[reportCallIssue, reportArgumentType]
            pin_memory=self.pin_memory,
            persistent_workers=False,
            batch_sampler=train_sampler,
        )

        for split_name, split_ds in self.tokenized_dataset_splits.items():
            if split_name == "train":
                continue

            sampler = self.build_sampler(split_ds, shuffle=False)

            out[split_name] = DataLoader[Any](
                dataset=split_ds,  # pyright: ignore[reportArgumentType]
                pin_memory=self.pin_memory,
                persistent_workers=False,
                batch_size=self.config.Ns + self.config.Nq,
                drop_last=self.config.drop_last,
                shuffle=False,
                sampler=sampler,
            )
        return out

    @override
    def build_model_with_loss(self) -> BaseModelWithLoss:
        return PCModelWithLoss(model=self.model, loss_fct=self.loss_fct)

    @override
    def create_static_container(self) -> None:
        self.static_sample_inputs = torch.randn(
            (
                self.config.n_classes * self.config.Ns,
                self.config.times,
                self.config.features,
            ),
            device=self.safe_device,
            dtype=self.safe_dtype,
        )
        self.static_query_inputs = torch.randn(
            (
                self.config.n_classes * self.config.Nq,
                self.config.times,
                self.config.features,
            ),
            device=self.safe_device,
            dtype=self.safe_dtype,
        )
        self.static_sample_classes = torch.randn(
            (self.config.n_classes * self.config.Ns),
            device=self.safe_device,
            dtype=self.safe_dtype,
        )
        self.static_query_classes = torch.randn(
            (self.config.n_classes * self.config.Nq),
            device=self.safe_device,
            dtype=self.safe_dtype,
        )
        self.static_class_labels = torch.randn(
            (self.config.n_classes),
            device=self.safe_device,
            dtype=self.safe_dtype,
        )

        self.static_input = torch.randn(
            (self.config.Ns + self.config.Nq, self.config.times, self.config.features),
            device=self.safe_device,
            dtype=self.safe_dtype,
        )
        self.static_label = torch.randn(
            (self.config.Ns + self.config.Nq),
            device=self.safe_device,
            dtype=self.safe_dtype,
        )

    def calc_trained_prototypes_batch(
        self,
        n_classes: int,
        model: torch.nn.Module,
        data_loader: DataLoader[Any],
        device: torch.device,
        dtype: torch.dtype,
    ):
        model.eval()

        running_class_values = torch.zeros(
            (n_classes, model.get_embedding_dim())  # pyright: ignore[reportCallIssue]
        ).to(device)
        running_class_freq = torch.zeros(n_classes).to(device)

        for batch in data_loader:
            # assign colums of the batch
            inputs = batch["input"]
            labels = batch["labels"]

            inputs = inputs.to(device, dtype=dtype)
            labels = labels.to(device, dtype=dtype)
            labels_one_hot = torch.nn.functional.one_hot(
                labels.to(dtype=torch.long), num_classes=n_classes
            )

            embeddings = model.embed(  # pyright: ignore[reportCallIssue, reportUnknownVariableType]
                inputs
            ).to(
                device
            )

            running_class_values = running_class_values + torch.matmul(
                torch.transpose(
                    labels_one_hot.to(dtype=embeddings.dtype), dim0=1, dim1=0
                ),
                embeddings,
            )
            running_class_freq = running_class_freq + torch.sum(labels_one_hot, dim=0)

        running_class_freq = torch.unsqueeze(running_class_freq, -1)
        running_class_freq = running_class_freq.repeat(
            (1, model.get_embedding_dim())  # pyright: ignore[reportCallIssue]
        )
        class_mean_prototypes = running_class_values / running_class_freq

        class_labels = torch.arange(start=0, end=n_classes, step=1)
        return class_mean_prototypes, class_labels

    @override
    def run_epoch(
        self,
        cblock: str,
        epoch: int,
        dataloader: DataLoader[Any],
    ) -> dict[str, torch.Tensor]:
        # Init Metrics
        total_loss = torch.tensor(0.0, device=self.safe_device, dtype=self.safe_dtype)
        confusion_matrix = torch.zeros(
            size=(self.config.n_classes, self.config.n_classes),
            device=self.safe_device,
            dtype=self.safe_dtype,
        )
        prob_confusion_matrix = torch.zeros(
            size=(self.config.n_classes, self.config.n_classes),
            device=self.safe_device,
            dtype=self.safe_dtype,
        )

        is_train = cblock == "train"

        # Set state of the model
        self.trainer_model.train() if is_train else self.trainer_model.eval()
        ctx = (  # pyright: ignore[reportUnknownVariableType]
            torch.enable_grad() if is_train else torch.inference_mode()
        )

        idx_sample_end = self.config.n_classes * self.config.Ns
        idx_query_end = self.config.n_classes * (self.config.Ns + self.config.Nq)
        with ctx:
            for batch in dataloader:
                inputs = batch["input"]
                labels = batch["labels"]

                if is_train:
                    self.optimizer.zero_grad(set_to_none=True)

                    sample_inputs = inputs[0:idx_sample_end]
                    query_inputs = inputs[idx_sample_end:idx_query_end]
                    sample_classes = labels[0:idx_sample_end]
                    query_classes = labels[idx_sample_end:idx_query_end]

                    class_labels = (  # pyright: ignore[reportUnknownVariableType]
                        torch.unique(sample_classes, sorted=True)
                    )

                    self.static_sample_inputs.copy_(sample_inputs, non_blocking=True)
                    self.static_query_inputs.copy_(query_inputs, non_blocking=True)
                    self.static_sample_classes.copy_(sample_classes, non_blocking=True)
                    self.static_query_classes.copy_(query_classes, non_blocking=True)
                    self.static_class_labels.copy_(class_labels, non_blocking=True)

                    # Train Step
                    with torch.autocast(
                        device_type=self.safe_device.type,
                        dtype=self.safe_amp_dtype,
                        enabled=self.safe_use_amp or False,
                    ):
                        loss, outputs = self.trainer_model(
                            static_query_inputs=self.static_query_inputs,
                            static_query_classes=self.static_query_classes,
                            static_sample_inputs=self.static_sample_inputs,
                            static_sample_classes=self.static_sample_classes,
                            static_class_labels=self.static_class_labels,
                        )

                    # Backward
                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        max_norm=1.0,
                        foreach=True,
                    )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    if self.scheduler is not None:
                        self.scheduler.step()

                    # Calculate CLS Statistics
                    loss = loss.detach()

                    if not torch.isfinite(loss):
                        raise ValueError("Non-finite loss detected: %s", loss.item())

                    # Metrics
                    total_loss += loss.item()

                    pred_idx = (
                        outputs[0]
                        .detach()
                        .max(dim=1)
                        .indices.to(dtype=torch.long, device=self.safe_device)
                    )
                    label_idx = query_classes.to(
                        dtype=torch.long, device=self.safe_device
                    )

                else:
                    self.static_input.copy_(inputs, non_blocking=True)
                    self.static_label.copy_(labels, non_blocking=True)

                    # class_labels=torch.unique(labels,sorted=True)
                    class_labels = torch.arange(end=self.config.n_classes)
                    self.static_class_labels.copy_(class_labels, non_blocking=True)

                    # Validation stept
                    with torch.autocast(
                        device_type=self.safe_device.type,
                        dtype=self.safe_amp_dtype,
                        enabled=self.safe_use_amp or False,
                    ):
                        loss, outputs = self.trainer_model(
                            static_query_inputs=self.static_input,
                            static_query_classes=self.static_label,
                            static_sample_inputs=None,
                            static_sample_classes=None,
                            static_class_labels=self.static_class_labels,
                        )
                    # Metrics
                    total_loss += loss.item()
                    pred_idx = (
                        outputs[0]
                        .detach()
                        .max(dim=1)
                        .indices.to(dtype=torch.long, device=self.safe_device)
                    )
                    label_idx = (
                        outputs[2]
                        .detach()
                        .to(dtype=torch.long, device=self.safe_device)
                    )

                confusion_matrix += multiclass_confusion_matrix(
                    input=pred_idx,
                    target=label_idx,
                    num_classes=self.config.n_classes,
                    normalize=None,
                )
                prob_confusion_matrix += self.create_p_confusion_matrix(
                    torch.nn.Softmax(dim=1)(outputs[0].detach()),
                    label_idx=label_idx,
                    num_classes=self.config.n_classes,
                )

            # Update log file
            self.logger_writer.inc_value("bottom")
            self.logger_writer.write_log()
            self.logger_writer.write_history_log(self.metric_storage["loss"])

        # Calculate prototypes
        if is_train:
            self.trainer_model.eval()

            trainer_model_origin = self.get_origin_model(self.trainer_model)
            with torch.no_grad():
                class_mean_prototypes, class_label = self.calc_trained_prototypes_batch(
                    n_classes=self.config.n_classes,
                    model=trainer_model_origin.model,
                    data_loader=dataloader,
                    device=self.safe_device,
                    dtype=self.safe_dtype,
                )
                trainer_model_origin.model.set_trained_prototypes(  # pyright: ignore[reportCallIssue]
                    prototypes=class_mean_prototypes, class_lables=class_label
                )
        # Calc final metrics for epoch
        results = self.calc_cls_performance_measures(
            confusion_matrix=confusion_matrix,
            prob_confusion_matrix=prob_confusion_matrix,
            n_classes=self.config.n_classes,
        )
        results.update({"loss": total_loss / len(dataloader)})

        # Save metrics
        self.add_metrics(
            metrics=results, storage=self.metric_storage, cblock=cblock, epoch=epoch
        )
        return results


class TEFeatureExtractorTrainer(ModelTrainerBase):
    # static container
    static_input: torch.Tensor
    static_label: torch.Tensor

    # metric container
    best_val_loss: torch.Tensor

    def __init__(
        self,
        runtime_context: RuntimeContext,
        config: TEFeatureExtractorTrainConfig,
        **kwargs: Any,
    ):
        super().__init__(
            runtime_context=runtime_context,
            config=config,
            **kwargs,
        )
        self.config = config

    @override
    def build_loss(self) -> torch.nn.Module:
        return feature_extractor_loss(
            pad_value=self.config.pad_value,
            loss_type=self.config.fe_loss_type,
            alpha=self.config.fe_loss_alpha,
            p_lambda=self.config.fe_loss_lambda,
            features_in=self.config.features,
        )

    @override
    def build_dataloaders(self):
        out: dict[str, DataLoader[Any]] = {}

        for split_name, split_ds in self.tokenized_dataset_splits.items():
            sampler = self.build_sampler(split_ds, shuffle=True)

            out[split_name] = DataLoader[Any](
                dataset=split_ds,  # pyright: ignore[reportArgumentType]
                batch_size=self.config.batch_size,
                pin_memory=self.pin_memory,
                drop_last=self.config.drop_last,
                num_workers=0,
                sampler=sampler,
                shuffle=not sampler,
            )

        return out

    @override
    def build_model_with_loss(self) -> BaseModelWithLoss:
        wrapper = TEFEModelWithLoss(model=self.model, loss_fct=self.loss_fct)
        wrapper.set_total_epochs(self.config.epochs)
        return wrapper

    @override
    def create_static_container(self) -> None:
        self.static_input = torch.randn(
            (self.config.batch_size, self.config.times, self.config.features),
            device=self.safe_device,
            dtype=self.safe_dtype,
        )
        self.static_label = torch.randn(
            (self.config.batch_size, self.config.times, self.config.features),
            device=self.safe_device,
            dtype=self.safe_dtype,
        )

    @override
    def create_metric_container(self) -> None:
        # Track total loss and all 7 FE diagnostic components
        self.metric_storage = self.create_metric_storage(
            metric_names=[
                "loss",
                "recon",
                "kld",
                "mmd",
                "magnitude",
                "pairwise_cosine",
                "mean_euc_distance",
                "decor",
            ],
            epochs=self.config.epochs,
            inc_test="test" in self.tokenized_dataset_splits,
        )
        self.best_val_loss = torch.tensor(
            float("inf"), device=self.safe_device, dtype=self.safe_dtype
        )

    def check_and_set_checkpoints_loss(self, epoch: int, val_loss: float | torch.Tensor):
        val_loss_t = (
            val_loss
            if isinstance(val_loss, torch.Tensor)
            else torch.tensor(val_loss, device=self.safe_device, dtype=self.safe_dtype)
        )
        if self.config.use_callback and val_loss_t <= self.best_val_loss:
            self.save_trainer_model()

            self.best_val_loss = val_loss_t
            self.metric_storage["checkpoints"][epoch] = 1
            self.elc = epoch + 1

    @override
    def run_epoch(
        self,
        cblock: str,
        epoch: int,
        dataloader: DataLoader[Any],
    ) -> dict[str, Any]:
        diag_names = (
            "recon",
            "kld",
            "mmd",
            "magnitude",
            "pairwise_cosine",
            "mean_euc_distance",
            "decor",
        )
        totals: dict[str, float] = {"loss": 0.0, **{k: 0.0 for k in diag_names}}

        is_train = cblock == "train"
        origin_wrapper = cast(TEFEModelWithLoss, self.get_origin_model(self.trainer_model))
        origin_wrapper.set_total_epochs(self.config.epochs)
        origin_wrapper.set_epoch(epoch)

        self.trainer_model.train() if is_train else self.trainer_model.eval()
        ctx = (  # pyright: ignore[reportUnknownVariableType]
            torch.enable_grad() if is_train else torch.inference_mode()
        )

        with ctx:
            for batch in dataloader:
                if is_train:
                    self.optimizer.zero_grad(set_to_none=True)

                self.static_input.copy_(batch["input"], non_blocking=True)
                self.static_label.copy_(batch["labels"], non_blocking=True)

                with torch.autocast(
                    device_type=self.safe_device.type,
                    dtype=self.safe_amp_dtype,
                    enabled=self.safe_use_amp or False,
                ):
                    loss, output, diagnostic = self.trainer_model(
                        static_input=self.static_input,
                        static_target=self.static_label,
                    )

                if is_train:
                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        max_norm=0.5,
                        foreach=True,
                    )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    if self.scheduler is not None:
                        self.scheduler.step()

                loss = loss.detach()
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite loss detected: %s", loss.item())

                totals["loss"] += float(loss.item())
                for name, val in zip(diag_names, diagnostic):
                    totals[name] += float(val.item()) if isinstance(val, torch.Tensor) else float(val)

                self.logger_writer.inc_value("bottom")
                self.logger_writer.write_log()
                self.logger_writer.write_history_log(self.metric_storage["loss"])

        n_batches = len(dataloader)
        results = {k: v / n_batches for k, v in totals.items()}
        self.add_metrics(
            metrics=results, storage=self.metric_storage, cblock=cblock, epoch=epoch
        )
        return results

    @override
    def run_epochs(self) -> None:
        tmp_epoch = 0
        for epoch in range(self.config.epochs):
            self.prepare_epoch(epoch)

            result_dict: dict[str, dict[str, Any]] = {}
            for split_name, split_ds in self.dataset_loaders.items():
                result_dict[split_name] = self.run_epoch(
                    cblock=split_name, epoch=epoch, dataloader=split_ds
                )

            self.logger_writer.reset_value(level="bottom")
            self.logger_writer.inc_value(level="middle")
            tmp_epoch = epoch + 1
            if "val" in result_dict:
                val_results = result_dict["val"]
                self.check_and_set_checkpoints_loss(
                    epoch=epoch, val_loss=val_results["loss"]
                )
                self.progress_logger.print_epoch_results(
                    trace=self.config.trace,
                    loss_only=True,
                    metric_storage=self.metric_storage,
                    epoch=epoch,
                    epochs=self.config.epochs,
                    total_steps=len(self.dataset_loaders["train"]),
                    metric_criterion="loss",
                    best_metric=None,
                    best_loss=self.best_val_loss,
                    elc=self.elc,
                )
                if self.check_convergence(result_dict["train"], epoch):
                    self.metric_storage["final_epoch"][0] = tmp_epoch
                    break
        self.metric_storage["final_epoch"][0] = tmp_epoch

    @override
    def check_convergence(
        self, train_results: dict[str, torch.Tensor], epoch: int
    ) -> bool:
        if (
            epoch > self.elc + self.config.patience
            and epoch
            > self.config.lr_warm_up_ratio * self.config.epochs + self.config.patience
        ):
            self.log("\n")
            return True
        return False
