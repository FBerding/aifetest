from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from aife_py.CLSDataCollators import DistributedBatchSampler, MetaLernerBatchSampler
from aife_py.CLSModelTrainers import PrototypeClassifierTrainer


class DummyTrainer:
    calculate_meta_batches = staticmethod(
        PrototypeClassifierTrainer.calculate_meta_batches
    )

    adjust_meta_batch_sizes = PrototypeClassifierTrainer.adjust_meta_batch_sizes

    adjust_dataloader_parameters = (
        PrototypeClassifierTrainer.adjust_dataloader_parameters
    )

    def __init__(
        self,
        use_ddp: bool = False,
        world_size: int = 1,
    ):
        self.use_ddp = use_ddp
        self.safe_world_size = world_size
        self.log = Mock()


@pytest.fixture
def trainer():
    return DummyTrainer()


@pytest.mark.parametrize(
    "cases_per_class, Ns, Nq, separate, expected",
    [
        # Without separate sampling
        ([3, 2, 4], 4, 3, False, 0),
        ([3, 2, 4], 1, 1, False, 1),
        ([7, 7, 7], 4, 3, False, 1),
        ([14, 14, 14], 4, 3, False, 2),
        ([14, 21, 28], 4, 3, False, 2),
        # With separate sampling
        ([3, 2, 4], 4, 3, True, 0),
        ([3, 2, 4], 1, 1, True, 1),
        ([7, 7, 7], 4, 3, True, 1),
        ([14, 14, 14], 4, 3, True, 2),
        ([14, 21, 28], 4, 3, True, 2),
        # Edge cases
        ([1, 1, 1], 1, 1, False, 0),
        ([1, 1, 1], 1, 1, True, 0),
        ([100, 2, 100], 1, 1, False, 1),
        ([100, 2, 100], 1, 1, True, 1),
    ],
)
def test_calculate_meta_batches(
    trainer,
    cases_per_class,
    Ns,
    Nq,
    separate,
    expected,
):
    result = trainer.calculate_meta_batches(
        cases_per_class=cases_per_class,
        Ns=Ns,
        Nq=Nq,
        separate=separate,
    )

    assert result == expected


@pytest.mark.parametrize(
    "cases_per_class, Ns, Nq",
    [
        ([10, 10], 0, 3),
        ([10, 10], 4, 0),
        ([10, 10], -1, 3),
        ([10, 10], 4, -1),
        ([], 4, 3),
    ],
)
def test_calculate_meta_batches_invalid_parameters(
    trainer,
    cases_per_class,
    Ns,
    Nq,
):
    with pytest.raises(ValueError):
        trainer.calculate_meta_batches(
            cases_per_class=cases_per_class,
            Ns=Ns,
            Nq=Nq,
            separate=False,
        )


@pytest.mark.parametrize("separate", [True, False])
@pytest.mark.parametrize(
    "cases_per_class, Ns, Nq, expected",
    [
        # No adjustment required
        ([20, 20, 20], 4, 3, (4, 3)),
        # Maximum possible batch size is 5 per class
        ([5, 5, 5], 4, 3, (3, 2)),
        # Smallest class limits the batch size
        ([3, 2, 4], 4, 3, (1, 1)),
        # Preserve the original ratio
        ([4, 4, 4], 4, 4, (2, 2)),
        # Asymmetric support/query ratio
        ([6, 6, 6], 6, 3, (4, 2)),
    ],
)
def test_adjust_meta_batch_sizes_single_process(
    trainer,
    cases_per_class,
    Ns,
    Nq,
    separate,
    expected,
):
    result = trainer.adjust_meta_batch_sizes(
        cases_per_class=cases_per_class,
        dataset_sizes={
            "train": sum(cases_per_class),
            "val": 100,
            "test": 100,
        },
        Ns=Ns,
        Nq=Nq,
        separate=separate,
        sampler_drop_last=True,
    )

    assert result == expected


@pytest.mark.parametrize("separate", [True, False])
@pytest.mark.parametrize(
    "world_size, drop_last, cases_per_class, expected",
    [
        # No adjustment required
        (2, True, [14, 14, 14], (4, 3)),
        # At least 2 global batches required
        (2, True, [10, 10, 10], (3, 2)),
        # At least 4 global batches required
        (4, True, [12, 12, 12], (2, 1)),
    ],
)
def test_adjust_meta_batch_sizes_ddp(
    world_size,
    drop_last,
    cases_per_class,
    separate,
    expected,
):
    trainer = DummyTrainer(
        use_ddp=True,
        world_size=world_size,
    )

    result = trainer.adjust_meta_batch_sizes(
        cases_per_class=cases_per_class,
        dataset_sizes={
            "train": sum(cases_per_class),
            "val": 100,
            "test": 100,
        },
        Ns=4,
        Nq=3,
        separate=separate,
        sampler_drop_last=drop_last,
    )

    assert result == expected


@pytest.mark.parametrize(
    "world_size, val_size, test_size, drop_last, expected",
    [
        (1, 100, 100, True, (4, 3)),
        (1, 5, 100, True, (3, 2)),
        (1, 100, 4, True, (2, 2)),
        (2, 10, 100, True, (3, 2)),
        (2, 100, 8, True, (2, 2)),
    ],
)
def test_adjust_meta_batch_sizes_eval_constraints(
    world_size,
    val_size,
    test_size,
    drop_last,
    expected,
):
    trainer = DummyTrainer(
        use_ddp=world_size > 1,
        world_size=world_size,
    )

    result = trainer.adjust_meta_batch_sizes(
        cases_per_class=[100, 100, 100],
        dataset_sizes={
            "train": 300,
            "val": val_size,
            "test": test_size,
        },
        Ns=4,
        Nq=3,
        separate=False,
        sampler_drop_last=drop_last,
    )

    assert result == expected


@pytest.mark.parametrize("separate", [True, False])
@pytest.mark.parametrize(
    "world_size, drop_last, cases_per_class",
    [
        # Cannot create enough batches for all ranks
        (2, True, [3, 2, 4]),
        # Too many distributed processes
        (4, True, [4, 4, 4]),
    ],
)
def test_adjust_meta_batch_sizes_no_valid_candidates(
    world_size,
    drop_last,
    cases_per_class,
    separate,
):
    trainer = DummyTrainer(
        use_ddp=world_size > 1,
        world_size=world_size,
    )

    with pytest.raises(
        ValueError,
        match="Cannot find valid Ns and Nq values",
    ):
        trainer.adjust_meta_batch_sizes(
            cases_per_class=cases_per_class,
            dataset_sizes={
                "train": sum(cases_per_class),
                "val": 100,
                "test": 100,
            },
            Ns=4,
            Nq=3,
            separate=separate,
            sampler_drop_last=drop_last,
        )


@pytest.mark.parametrize(
    "empty_split",
    ["train", "val", "test"],
)
def test_adjust_meta_batch_sizes_empty_dataset(
    trainer,
    empty_split,
):
    dataset_sizes = {
        "train": 30,
        "val": 20,
        "test": 20,
    }

    dataset_sizes[empty_split] = 0

    with pytest.raises(
        ValueError,
        match=f"Dataset '{empty_split}' is empty",
    ):
        trainer.adjust_meta_batch_sizes(
            cases_per_class=[10, 10, 10],
            dataset_sizes=dataset_sizes,
            Ns=4,
            Nq=3,
            separate=False,
            sampler_drop_last=True,
        )


@pytest.mark.parametrize("separate", [True, False])
@pytest.mark.parametrize("shuffle", [True, False])
@pytest.mark.parametrize(
    "cases_per_class, Ns, Nq",
    [
        ([3, 2, 4], 1, 1),
        ([7, 7, 7], 4, 3),
        ([14, 21, 28], 4, 3),
        ([10, 20, 30], 3, 2),
        ([100, 50, 25], 2, 3),
        ([3, 2, 4], 4, 3),
    ],
)
def test_calculated_batches_match_sampler(
    trainer,
    cases_per_class,
    Ns,
    Nq,
    separate,
    shuffle,
):
    targets = torch.repeat_interleave(
        torch.arange(len(cases_per_class)),
        torch.tensor(cases_per_class),
    )

    expected = trainer.calculate_meta_batches(
        cases_per_class=cases_per_class,
        Ns=Ns,
        Nq=Nq,
        separate=separate,
    )

    if expected == 0:
        with pytest.raises(ValueError):
            MetaLernerBatchSampler(
                targets=targets,
                Ns=Ns,
                Nq=Nq,
                separate=separate,
                shuffle=shuffle,
                seed=0,
            )
        return

    sampler = MetaLernerBatchSampler(
        targets=targets,
        Ns=Ns,
        Nq=Nq,
        separate=separate,
        shuffle=shuffle,
        seed=0,
    )

    assert len(sampler) == expected
    assert len(list(sampler)) == expected


@pytest.mark.parametrize("world_size", [1, 2, 4])
@pytest.mark.parametrize("drop_last", [True])
@pytest.mark.parametrize("separate", [True, False])
def test_adjusted_parameters_create_valid_distributed_sampler(
    world_size,
    drop_last,
    separate,
):
    trainer = DummyTrainer(
        use_ddp=True,
        world_size=world_size,
    )

    cases_per_class = [12, 15, 20]

    targets = torch.repeat_interleave(
        torch.arange(len(cases_per_class)),
        torch.tensor(cases_per_class),
    )

    Ns, Nq = trainer.adjust_meta_batch_sizes(
        cases_per_class=cases_per_class,
        dataset_sizes={
            "train": len(targets),
            "val": 100,
            "test": 100,
        },
        Ns=4,
        Nq=3,
        separate=separate,
        sampler_drop_last=drop_last,
    )

    batch_sampler = MetaLernerBatchSampler(
        targets=targets,
        Ns=Ns,
        Nq=Nq,
        separate=separate,
        shuffle=True,
        seed=0,
    )

    batches_per_rank = []

    for rank in range(world_size):
        sampler = DistributedBatchSampler(
            batch_sampler=batch_sampler,
            rank=rank,
            world_size=world_size,
            drop_last=drop_last,
        )

        batches = list(sampler)

        assert len(batches) > 0
        assert len(batches) == len(sampler)

        for batch in batches:
            assert len(batch) == len(cases_per_class) * (Ns + Nq)

        batches_per_rank.append(len(batches))

    assert len(set(batches_per_rank)) == 1


class DummyDataset:
    def __init__(self, targets):
        self.targets = torch.tensor(targets)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, key):
        if key == "labels":
            return self.targets

        raise KeyError(key)


@pytest.mark.parametrize("separate", [True, False])
def test_adjust_dataloader_parameters(
    trainer,
    separate,
):
    trainer.config = SimpleNamespace(
        Ns=4,
        Nq=3,
        sampling_separate=separate,
        drop_last=True,
    )

    trainer.tokenized_dataset_splits = {
        "train": DummyDataset([0, 0, 0, 1, 1, 2, 2, 2, 2]),
        "val": DummyDataset([0] * 20),
        "test": DummyDataset([0] * 20),
    }

    trainer.adjust_dataloader_parameters()

    assert trainer.config.Ns == 1
    assert trainer.config.Nq == 1

    trainer.log.assert_called_once()


def test_adjust_dataloader_parameters_no_adjustment(
    trainer,
):
    trainer.config = SimpleNamespace(
        Ns=4,
        Nq=3,
        sampling_separate=False,
        drop_last=True,
    )

    trainer.tokenized_dataset_splits = {
        "train": DummyDataset([0] * 20 + [1] * 20 + [2] * 20),
        "val": DummyDataset([0] * 20),
        "test": DummyDataset([0] * 20),
    }

    trainer.adjust_dataloader_parameters()

    assert trainer.config.Ns == 4
    assert trainer.config.Nq == 3

    trainer.log.assert_not_called()
