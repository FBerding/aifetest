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

import math
from collections.abc import Iterator
from typing import Any

import torch
from torch.nn.parameter import Parameter


def get_Optimizer(
    optimizer_method: str,
    params: Iterator[Parameter],
    lr_rate: float,
):
    if optimizer_method == "Adam":
        return torch.optim.Adam(
            lr=lr_rate,
            params=params,
            weight_decay=1e-2,
        )
    elif optimizer_method == "RMSprop":
        return torch.optim.RMSprop(
            lr=lr_rate,
            params=params,
            momentum=0.90,
        )
    elif optimizer_method == "AdamW":
        return torch.optim.AdamW(
            lr=lr_rate,
            params=params,
            weight_decay=lr_rate / 10,
            amsgrad=True,
        )
    elif optimizer_method == "SGD":
        return torch.optim.SGD(
            params=params,
            lr=lr_rate,
            momentum=0.90,
            dampening=0,
            weight_decay=0,
            nesterov=False,
            maximize=False,
            foreach=None,
            differentiable=False,
            fused=None,
        )
    elif optimizer_method == "None":
        return None
    else:
        raise ValueError(f"Unknown optimizer method: {optimizer_method!r}")


def get_lr_scheduler(
    optimizer: Any,
    scheduler_type: str,
    lr_warm_up_ratio: float,
    total_epochs: int,
    batches_per_epoch: int,
    max_lr: float,
    min_lr: float,
):
    # Convert epoch counts to batch steps since scheduler.step() runs per batch
    warm_up_epochs = math.floor(total_epochs * lr_warm_up_ratio)
    warm_up_steps = warm_up_epochs * batches_per_epoch
    main_steps = max(1, (total_epochs - warm_up_epochs) * batches_per_epoch)

    if scheduler_type == "Linear":
        scheduler_main = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=1.0,
            end_factor=min_lr / max_lr,
            total_iters=main_steps,
        )
    elif scheduler_type == "Cyclic":
        scheduler_main = torch.optim.lr_scheduler.CyclicLR(
            optimizer, base_lr=min_lr, max_lr=max_lr, step_size_up=5 * batches_per_epoch
        )
    elif scheduler_type == "CosineAnnealing":
        scheduler_main = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=main_steps, eta_min=0.0, last_epoch=-1
        )
    elif scheduler_type == "None":
        return None
    else:
        raise ValueError(f"Unknown scheduler type: {scheduler_type!r}")

    if warm_up_steps > 0:
        scheduler_warm_up = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=min_lr / max_lr,
            end_factor=1.0,
            total_iters=warm_up_steps,
        )
        return torch.optim.lr_scheduler.SequentialLR(
            schedulers=[scheduler_warm_up, scheduler_main],
            optimizer=optimizer,
            milestones=[warm_up_steps],
        )
    return scheduler_main
