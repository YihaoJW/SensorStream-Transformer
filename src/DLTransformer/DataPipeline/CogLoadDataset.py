import random
from functools import partial
from pathlib import Path
from typing import List, Dict, Optional, Callable, Any

import lightning as L
import msgpack_numpy as m
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from .DatasetTransformation import DictRandomEnhancement


class CogLoadDataFactory(L.LightningDataModule):

    def __init__(self,
                 msgpack_path: Path,
                 fold: int,
                 batch_size: int,
                 transform: Optional[Callable[[Dict[str, np.array]], Dict[str, np.array]]] = None,
                 **kwargs):
        super().__init__()
        assert fold >= 0, "fold must be greater than or equal to 0"
        self.fold = fold
        msgpack_path = Path(msgpack_path)
        # Check path exists
        if not msgpack_path.exists():
            raise FileNotFoundError(f"msgpack path not found at {msgpack_path}")
        # Get all the msgpack files
        msgpack_files = list(msgpack_path.glob("*.msgpack"))
        # Sort the files
        msgpack_files.sort()

        self.msgpack_list = msgpack_files
        self.batch_size = batch_size
        self.train_dataset: Optional[CogLoadDataset] = None
        self.val_dataset: Optional[CogLoadDataset] = None
        self.transform = transform

    def update_transform(self, transform: Optional[Callable[[Dict[str, np.array]], Dict[str, np.array]]]):
        if self.train_dataset is not None:
            self.train_dataset.update_transform(transform)
        if self.val_dataset is not None:
            self.val_dataset.update_transform(transform)
        self.transform = transform

    def read_msgpack(self, path: Path) -> List[Dict]:
        with open(path, "rb") as f:
            return m.unpack(f)

    def check_exists(self, path: Path) -> bool:
        return path.exists()

    def prepare_data(self) -> None:
        # Check if the msgpack files exist and fold within the range and msgpack files are readables
        for msgpack_file in self.msgpack_list:
            if not self.check_exists(msgpack_file):
                raise FileNotFoundError(f"msgpack file not found at {msgpack_file}")
        if self.fold >= len(self.msgpack_list):
            raise ValueError(f"fold {self.fold} is greater than the number of msgpack files {len(self.msgpack_list)}")

    def setup(self, stage: str = None):
        # Read the msgpack files (list of dictionaries after msgpack load)
        data_list = [self.read_msgpack(msgpack_file) for msgpack_file in self.msgpack_list]
        # Split the data into train and val based on the self.fold
        train_data_list = sum(data_list[:self.fold] + data_list[self.fold + 1:], [])
        val_data_list = data_list[self.fold]
        # Create the datasets
        self.train_dataset = CogLoadDataset(msgpack=train_data_list, transform=self.transform)
        self.val_dataset = CogLoadDataset(msgpack=val_data_list, transform=self.transform)

    def train_dataloader(self) -> DataLoader:
        if self.train_dataset is not None:
            return DataLoader(
                self.train_dataset,
                collate_fn=CogLoadDataset.collate_function_generator(),
                batch_size=self.batch_size,
                shuffle=True
                # batch_sampler=DistributedCogLoadBucketSampler(self.train_dataset,
                #                                               batch_size=self.batch_size,
                #                                               shuffle=False)
            )
        else:
            raise ValueError("train_dataset is None")

    def val_dataloader(self) -> DataLoader:
        if self.val_dataset is not None:
            return DataLoader(
                self.val_dataset,
                collate_fn=CogLoadDataset.collate_function_generator(),
                batch_size=self.batch_size,
                shuffle=False
                # batch_sampler=DistributedCogLoadBucketSampler(self.val_dataset,
                #                                               batch_size=self.batch_size,
                #                                               shuffle=False)
            )
        else:
            raise ValueError("val_dataset is None")


class CogLoadDataset(Dataset):

    def __init__(self, msgpack: List[Dict],
                 transform: Optional[Callable[[Dict[str, np.array]], Dict[str, np.array]]] = None):
        self.transform = transform
        self.msgpack = msgpack

    def __len__(self):
        return len(self.msgpack)

    def update_transform(self, transform: Optional[Callable[[Dict[str, np.array]], Dict[str, np.array]]]):
        self.transform = transform

    def __getitem__(self, idx):
        """
        accelerometer:
        ppg:
        temperature:
        eda:
        binary_label:
        """
        data_raw = self.msgpack[idx]
        data = self.transform(data_raw) if self.transform is not None else data_raw
        x = (torch.tensor(data["accelerometer"], dtype=torch.float32),  # (T,C,C2)
             torch.tensor(data["ppg"], dtype=torch.float32),
             torch.tensor(data["temperature"], dtype=torch.float32),
             torch.tensor(data["eda"], dtype=torch.float32),
             torch.ones((data["eda"].shape[0]), dtype=torch.bool))
        y = torch.tensor(data["binary_label"], dtype=torch.float32)
        return x, y

    @classmethod
    def collate_function_generator(cls):
        return partial(
            bare_collate_function)


def bare_collate_function(batch_data: List):
    x_batch, y_batch = (tuple(item) for item in zip(*batch_data))
    acc, ppg, temp, eda, mask = (list(item) for item in zip(*x_batch))
    pad_acc = torch.nn.utils.rnn.pad_sequence(acc, batch_first=True, padding_value=0.0)
    pad_ppg = torch.nn.utils.rnn.pad_sequence(ppg, batch_first=True, padding_value=0.0)
    pad_temp = torch.nn.utils.rnn.pad_sequence(temp, batch_first=True, padding_value=0.0)
    pad_eda = torch.nn.utils.rnn.pad_sequence(eda, batch_first=True, padding_value=0.0)
    pad_mask = torch.nn.utils.rnn.pad_sequence(mask, batch_first=True, padding_value=False)

    return (pad_acc, pad_ppg, pad_temp, pad_eda, pad_mask), torch.stack(y_batch, dim=0).unsqueeze(-1)


class DistributedCogLoadBucketSampler(DistributedSampler[List[int]]):
    """
    Distributed bucket sampler for variable-length sequence datasets.

    Args:
        dataset: Dataset used for sampling.
        batch_size: Number of samples per batch.
        shuffle: Whether to shuffle batches between epochs.
        drop_last: Whether to drop the last incomplete batch.
        seed: Random seed for shuffling.
        get_length_fn: Callable to determine sequence length for each sample.
        num_replicas: Number of distributed replicas. Defaults to world_size from distributed package.
        rank: Rank of the current process. Defaults to rank from distributed package.
    """

    def __init__(
            self,
            dataset: Any,
            batch_size: int,
            shuffle: bool = True,
            drop_last: bool = False,
            seed: int = 42,
            get_length_fn: Optional[Callable[[int], int]] = None,
            num_replicas: Optional[int] = None,
            rank: Optional[int] = None,
    ):
        super().__init__(dataset=dataset, num_replicas=num_replicas, rank=rank, shuffle=shuffle, seed=seed)

        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = seed

        # Length function
        if get_length_fn is None:
            get_length_fn = lambda idx: dataset[idx][0][0].shape[0]  # Assume first time series gives length
        self.get_length_fn = get_length_fn

        # Initialize and sort indices by length
        self.indices = list(range(len(dataset)))
        self.indices.sort(key=self.get_length_fn)
        # Calculate number of samples per rank
        self.num_samples = len(self.indices)
        self.num_samples_per_rank = (self.num_samples + self.num_replicas - 1) // self.num_replicas  # Ceiling division

    def set_epoch(self, epoch: int):
        """
        Updates the sampler for a new epoch.
        """
        super().set_epoch(epoch)  # Sync with distributed training

        if self.shuffle:
            # Shuffle indices while maintaining bucketed order
            g = torch.Generator()
            g.manual_seed(self.seed + self.epoch)

            # Shuffle within buckets
            bucket_size = self.batch_size * self.num_replicas
            buckets = [
                self.indices[i: i + bucket_size]
                for i in range(0, len(self.indices), bucket_size)
            ]
            for bucket in buckets:
                random.shuffle(bucket)

            # Flatten buckets back into indices
            self.indices = [idx for bucket in buckets for idx in bucket]

    def __iter__(self):
        """
        Generates mini-batches for this rank.
        """
        # Slice indices for this rank
        start = self.rank * self.num_samples_per_rank
        end = start + self.num_samples_per_rank
        local_indices = self.indices[start:end]

        # Group into mini-batches
        local_batches = [
            local_indices[i: i + self.batch_size]
            for i in range(0, len(local_indices), self.batch_size)
        ]
        if self.drop_last and local_batches and len(local_batches[-1]) < self.batch_size:
            local_batches.pop()

        # Yield mini-batches
        for batch in local_batches:
            yield batch


class CogLoadDataEnhancement(DictRandomEnhancement):

    def __call__(self, data: Dict[str, np.array]) -> Dict[str, np.array]:
        if np.random.rand() < self.augment_ratio:
            data["accelerometer"] = self.vector_augmentation(data["accelerometer"],
                                                             noise_strength=self.noise_strength,
                                                             abnormal_noise_strength=self.abnormal_noise_strength,
                                                             static_noise=self.static_offset)
            data["ppg"] = self.vector_augmentation(data["ppg"],
                                                   noise_strength=self.noise_strength,
                                                   abnormal_noise_strength=self.abnormal_noise_strength,
                                                   static_noise=self.static_offset)
            data["temperature"] = self.vector_augmentation(data["temperature"],
                                                           noise_strength=self.noise_strength,
                                                           abnormal_noise_strength=self.abnormal_noise_strength,
                                                           static_noise=self.static_offset)
            data["eda"] = self.vector_augmentation(data["eda"],
                                                   noise_strength=self.noise_strength,
                                                   abnormal_noise_strength=self.abnormal_noise_strength,
                                                   static_noise=self.static_offset)
        return data
