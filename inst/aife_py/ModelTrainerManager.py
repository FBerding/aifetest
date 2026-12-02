# This file is part of the R package "aifeducation".
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License version 3 as published by
# the Free Software Foundation.
#
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>


from pathlib import Path
from typing import Any

import torch

from .aife_device import resolve_ddp_backend, resolve_device_dtype
from .aife_types import ddp_backend_name
from .CLSConfigs import (
    BaseTrainConfig,
    PrototypeClassifierTrainConfig,
    StandardClassifierTrainConfig,
    TEFeatureExtractorTrainConfig,
)
from .CLSModelTrainers import (
    ModelTrainerBase,
    PrototypeClassifierTrainer,
    StandardClassifierTrainer,
    TEFeatureExtractorTrainer,
)
from .logging_utils import get_logger
from .runtime.context import RuntimeContext
from .runtime.runners import run_training_ddp, run_training_single

TRAINER_CLS: dict[str, type[ModelTrainerBase]] = {
    "ClassifierStandard": StandardClassifierTrainer,
    "ClassifierPrototype": PrototypeClassifierTrainer,
    "TEFeatureExtractor": TEFeatureExtractorTrainer,
}
TRAINER_CONFIG_CLS: dict[str, type[BaseTrainConfig]] = {
    "ClassifierStandard": StandardClassifierTrainConfig,
    "ClassifierPrototype": PrototypeClassifierTrainConfig,
    "TEFeatureExtractor": TEFeatureExtractorTrainConfig,
}


logger = get_logger("aife_py.trainer_manager")


class ModelTrainerManager:
    tokenized_dataset_dir: str
    model_args: dict[str, Any]
    reduced_train_args: dict[str, Any]

    def __init__(
        self,
        model_type: str,
        ddp_use: bool,
        train_args: dict[str, Any],
        tmp_dir: str,
    ):
        self.model_type = model_type
        self.ddp_use = ddp_use
        self.train_args = train_args
        self.reduced_train_args = self.train_args.copy()
        self.tmp_dir = tmp_dir

        self.metric_storage_path = Path(self.tmp_dir) / "metric_storage.npz"

        self.device, self.dtype = resolve_device_dtype()
        self.backend: ddp_backend_name = resolve_ddp_backend(device=self.device)

        self.trainer_cls: type[ModelTrainerBase] = TRAINER_CLS[self.model_type]
        self.trainer_config_cls: type[BaseTrainConfig] = TRAINER_CONFIG_CLS[
            self.model_type
        ]

    def init_trainer(self):
        self.prepare_data()

        # Add cnfig Information
        return self.trainer_cls(
            runtime_context=RuntimeContext(),
            config=self.trainer_config_cls(**self.reduced_train_args),
            tokenized_dataset_dir=self.tokenized_dataset_dir,
            model_args=self.model_args,
            metric_storage_path=self.metric_storage_path,
        )

    def calc_lr_rate(self, epochs: int):
        # Init Trainer
        trainer = self.init_trainer()
        # Start Estimation
        estimates = trainer.calc_lr_rate(epochs)
        return estimates

    def prepare_data(self):
        # --- Model Args ---
        self.model_args = {
            "model_class_name": self.train_args["model"].__class__.__name__,
            "model_config": self.train_args["model"].config,
            "model_weights_path": f"{self.tmp_dir}/nn_weights.pt",
        }

        torch.save(
            self.train_args["model"].state_dict(), self.model_args["model_weights_path"]
        )

        self.reduced_train_args.pop("model")
        # ----------------

        # --- Datasets ---
        self.tokenized_dataset_dir = f"{self.tmp_dir}/tokenized_datasets"

        for split_name in ("train", "val", "test"):
            arg_name = f"{split_name}_data"
            if arg_name in self.train_args:
                self.reduced_train_args.pop(arg_name, None)

                if self.train_args[arg_name] is not None:
                    dataset_path = f"{self.tokenized_dataset_dir}/{split_name}_dataset"
                    self.train_args[arg_name].save_to_disk(dataset_path)
        # ----------------

        # --- Class Weights ---
        if "class_weights" in self.reduced_train_args:
            self.reduced_train_args["class_weights"] = (
                self.reduced_train_args["class_weights"].numpy().tolist()
            )
        # ----------------

    def do_training(self):
        self.prepare_data()

        # If no ddp should be used
        if self.ddp_use == False:
            run_training_single(
                device=self.device,
                dtype=self.dtype,
                trainer_cls=self.trainer_cls,  # pyright: ignore[reportArgumentType]
                # trainer parameters for init method below:
                config=self.trainer_config_cls(**self.reduced_train_args),
                tokenized_dataset_dir=self.tokenized_dataset_dir,
                model_args=self.model_args,
                metric_storage_path=self.metric_storage_path,
            )
        # If ddp should be used
        else:
            run_training_ddp(
                backend=self.backend,
                device=self.device,
                dtype=self.dtype,
                trainer_cls=self.trainer_cls,  # pyright: ignore[reportArgumentType]
                # trainer parameters for init method below:
                config=self.trainer_config_cls(**self.reduced_train_args),
                tokenized_dataset_dir=self.tokenized_dataset_dir,
                model_args=self.model_args,
                metric_storage_path=self.metric_storage_path,
            )

        return ModelTrainerBase.load_metric_storage(self.metric_storage_path)
