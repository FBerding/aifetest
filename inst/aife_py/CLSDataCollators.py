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

from collections.abc import Iterator
from itertools import chain, islice

import torch
from torch.utils.data import Sampler


class MetaLernerBatchSampler(Sampler[list[int]]):
    def __init__(
        self,
        targets,
        Ns,
        Nq,
        separate: bool,
        shuffle: bool,
        seed: int = 0,
    ):
        if Ns < 1 or Nq < 1:
            raise ValueError("Ns and Nq must be positive.")

        if targets.ndim != 1 or targets.numel() == 0:
            raise ValueError("Targets must be one-dimensional and not be empty.")

        self.Ns = Ns
        self.Nq = Nq
        self.separate = separate
        self.shuffle = shuffle

        self.seed = seed
        self.epoch = 0

        generator = torch.Generator()
        generator.manual_seed(self.seed)

        targets = targets.cpu()
        self.classes = torch.unique(targets)
        self.n_classes = len(self.classes)
        self.batch_size = self.n_classes * (self.Ns + self.Nq)

        self.indices_per_class = {}
        self.cases_per_class = {}
        self.batches_per_class = {}

        for c in self.classes:
            c_int = int(c.item())
            self.indices_per_class[c_int] = torch.where(targets == c)[0]
            self.cases_per_class[c_int] = len(self.indices_per_class[c_int])

        self.query_indices_per_class = {}
        self.sample_indices_per_class = {}

        if self.separate:
            for c in self.classes:
                c_int = int(c.item())
                n_cases = self.cases_per_class[c_int]
                # Calculate split
                n_sample = int(round(self.Ns / (self.Ns + self.Nq) * n_cases))
                n_sample = max(1, min(n_sample, n_cases - 1))
                n_query = n_cases - n_sample
                # Shuffle
                permutation = self.indices_per_class[c_int][
                    torch.randperm(n_cases, generator=generator)
                ]
                # Assign to sample and query
                self.sample_indices_per_class[c_int] = permutation[:n_sample]
                self.query_indices_per_class[c_int] = permutation[n_sample:]
                self.batches_per_class[c_int] = min(
                    len(self.sample_indices_per_class[c_int]) // self.Ns,
                    len(self.query_indices_per_class[c_int]) // self.Nq,
                )
        else:
            for c in self.classes:
                c_int = int(c.item())

                self.batches_per_class[c_int] = self.cases_per_class[c_int] // (
                    self.Ns + self.Nq
                )
        self.number_batches = min(self.batches_per_class.values())

        if self.number_batches == 0:
            raise ValueError(
                "Cannot create any meta-learning batches. "
                f"Ns={self.Ns}, Nq={self.Nq}, "
                f"Cases per class={self.cases_per_class}, "
                f"Batches per class={self.batches_per_class}."
            )

    def __iter__(self) -> Iterator[list[int]]:
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)

        samples_dict = {}
        queries_dict = {}
        for c in self.classes:
            c_int = int(c.item())
            if self.separate:
                s_idx = self.sample_indices_per_class[c_int]
                q_idx = self.query_indices_per_class[c_int]
                if self.shuffle:
                    s_idx = s_idx[torch.randperm(len(s_idx), generator=generator)]
                    q_idx = q_idx[torch.randperm(len(q_idx), generator=generator)]
                samples_dict[c_int] = s_idx
                queries_dict[c_int] = q_idx
            else:
                idx = self.indices_per_class[c_int]
                if self.shuffle:
                    idx = idx[torch.randperm(len(idx), generator=generator)]
                samples_dict[c_int] = idx

        # Create Batches
        for i in range(self.number_batches):
            final_batch = []
            if self.separate:
                # Ns
                for c in self.classes:
                    c_int = int(c.item())
                    start, end = i * self.Ns, (i + 1) * self.Ns
                    final_batch.extend(samples_dict[c_int][start:end].tolist())
                # Nq
                for c in self.classes:
                    c_int = int(c.item())
                    start, end = i * self.Nq, (i + 1) * self.Nq
                    final_batch.extend(queries_dict[c_int][start:end].tolist())
            else:
                step = self.Ns + self.Nq
                # Ns
                for c in self.classes:
                    c_int = int(c.item())
                    start = i * step
                    end = start + self.Ns
                    final_batch.extend(samples_dict[c_int][start:end].tolist())
                # Nq
                for c in self.classes:
                    c_int = int(c.item())
                    start = i * step + self.Ns
                    end = start + self.Nq
                    final_batch.extend(samples_dict[c_int][start:end].tolist())
            yield final_batch

    def __len__(self) -> int:
        return self.number_batches

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch


class DistributedBatchSampler(Sampler[list[int]]):
    def __init__(
        self,
        batch_sampler: Sampler[list[int]],
        rank: int,
        world_size: int,
        drop_last: bool = False,
    ) -> None:

        if world_size < 1:
            raise ValueError("World size must be positive.")

        if not 0 <= rank < world_size:
            raise ValueError(f"Invalid rank={rank} for world_size={world_size}.")

        self.batch_sampler = batch_sampler
        self.rank = rank
        self.world_size = world_size
        self.drop_last = drop_last

        self.total_batches = len(batch_sampler)

        self.batches_per_rank = (
            self.total_batches // self.world_size
            if self.drop_last
            else (self.total_batches + self.world_size - 1) // self.world_size
        )

        self.usable_batches = self.batches_per_rank * self.world_size

        if self.batches_per_rank == 0:
            raise ValueError(
                "Not enough batches for distributed training. "
                f"Total batches={self.total_batches}, "
                f"World size={self.world_size}, "
                f"Drop last={self.drop_last}."
            )

    def __iter__(self) -> Iterator[list[int]]:
        batches = iter(self.batch_sampler)

        padding_size = self.usable_batches - self.total_batches

        if padding_size > 0:
            batches = chain(
                batches,
                islice(
                    self._repeat_batches(),
                    padding_size,
                ),
            )

        return islice(
            batches,
            self.rank,
            self.usable_batches,
            self.world_size,
        )

    def _repeat_batches(self) -> Iterator[list[int]]:
        while True:
            yield from self.batch_sampler

    def __len__(self) -> int:
        return self.batches_per_rank

    def set_epoch(self, epoch: int) -> None:
        if hasattr(self.batch_sampler, "set_epoch"):
            self.batch_sampler.set_epoch(epoch)
