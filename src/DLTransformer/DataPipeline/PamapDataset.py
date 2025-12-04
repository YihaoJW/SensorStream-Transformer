from pathlib import Path
from typing import Dict, Optional, Callable, Tuple, Union, List

import lightning as L
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, Dataset, ConcatDataset

from .DatasetTransformation import DictRandomEnhancement


class PamapDataFactory(L.LightningDataModule):
    def __init__(self,
                 load_path: Union[Path, str],
                 time_steps: int = 50,
                 downsample_ratio: int = 10,
                 lag: int = 60,
                 min_eval_lag=80,
                 batch_size: int = 16,
                 transform: Optional[Callable[[Dict[str, np.array]], Dict[str, np.array]]] = None,
                 train_test_ratio: float = 4,
                 increment: int = 1,
                 overlaps: float = 0.3,
                 imus: Optional[List[int]] = None):
        super().__init__()
        """
        PamapDataFactory for loading and processing the Pamap dataset.
        time_steps: Number of time steps group into patch and used as single timestep.
        lag: Number of time steps to look back for each prediction.
        eval_min_lag: lag defined for minimal that can be used for evaluation. Train and eval larger than lag. 
                      If not meet, data will not considered for evaluation and all data will feed for training only.
        train_test_ratio: Ratio of training data to total data. it will maintain minimal lag for evaluation. 
                          4 means 4:1 ratio of training to evaluation data. which is 0.8
        time_steps is the number of time steps that are grouped into a single timestep.
        lag is the number of grouped time steps to look back for each prediction.
        overlap the data must contain in second part of data.
        """
        self.load_path = Path(load_path)
        # Path must be a directory
        if not self.load_path.is_dir():
            raise ValueError(f"Load path {self.load_path} must be a directory containing CSV files.")
        self.time_steps = time_steps
        self.lag = lag
        self.eval_min_lag = min_eval_lag
        assert self.lag <= min_eval_lag, "lag must be smaller than eval_min_lag"
        self.row_required = time_steps * lag
        self.eval_row_required = time_steps * min_eval_lag
        assert downsample_ratio > 0 and time_steps % downsample_ratio == 0, "downsample_ratio must divide time_steps"
        self.downsample_ratio = downsample_ratio
        self.batch_size = batch_size
        self.transform = transform
        self.train_test_ratio = train_test_ratio
        self.train_stack_df: List[pd.DataFrame] = []
        self.eval_stack_df: List[pd.DataFrame] = []
        self.train_stack: Optional[List[PamapDataset]] = None
        self.eval_stack: Optional[List[PamapDataset]] = None
        self.increment = increment
        self.overlaps = overlaps
        assert 0 < overlaps < 1, "overlaps must be in range (0, 1)"
        self.start_imu = [3, 20, 37] if imus is None else imus
        self.train_ds = None
        self.eval_ds = None

    @staticmethod
    def get_activate_list() -> List[int]:
        """
        Returns the list of active identifiers.

        This method provides a predefined list of integers representing active
        identifiers. These values are meant to signify specific active states
        or items in a system.

        Overrides this method to return a custom list of active identifiers different from the pamap2 dataset.

        :return: A list of integers representing active identifiers.
        :rtype: List[int]
        """
        return [1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 16, 17, 18, 19, 20, 24]

    def activate_id_map(self, input_df: pd.DataFrame) -> pd.DataFrame:
        """
        Dataframe do not have a header and index, activate id is at the 1st column(after at 0-th timestamp).
        Map activation IDs from experiment ID to unified ID for training.
        :return: final dataframe
        """
        map_dict = {
            old_idx: idx for idx, old_idx in enumerate(self.get_activate_list())
        }
        # data frame cannot contain 0
        assert 0 not in input_df.iloc[:, 1].unique(), "0 is not allowed since it is undefined."
        # raise NaN on activate_id
        assert input_df.iloc[:, 1].notna().all(), "All activation IDs must be finite (not NaN)."
        input_df.iloc[:, 1] = input_df.iloc[:, 1].astype('int64').map(map_dict)
        return input_df

    def prepare_data(self) -> None:
        list_df = [pd.read_csv(x, index_col=None, header=None) for x in self.load_path.glob("*.csv")]

        for df in list_df:
            # check if row larger than 2 * eval_row_required
            df = self.activate_id_map(df)
            shape_rounded = (df.shape[0] // self.time_steps) * self.time_steps
            df_round = df.iloc[:shape_rounded, :]
            if shape_rounded > 2 * self.eval_row_required:
                if shape_rounded > (self.train_test_ratio + 1) * self.eval_row_required:
                    # a full train test split is possible
                    cut = shape_rounded // (self.train_test_ratio + 1) * self.train_test_ratio
                    cut = cut // self.time_steps * self.time_steps
                    cut = int(cut)
                    self.train_stack_df.append(df_round.iloc[:cut, :])
                    self.eval_stack_df.append(df_round.iloc[cut:, :])
                else:
                    # not enough data for train test split, keep minmal eval data at end, all other go to train
                    cut = shape_rounded - self.eval_row_required
                    cut = int(cut)
                    self.train_stack_df.append(df_round.iloc[:cut, :])
                    self.eval_stack_df.append(df_round.iloc[cut:, :])
            else:
                # not enough data for train test split requirement which max at 1:1 and with minimal eval data rows
                self.train_stack_df.append(df_round)

    def setup(self, stage: str = None) -> None:
        self.train_stack = [
            PamapDataset(df, time_steps=self.time_steps, lag=self.lag, transform=self.transform,
                         increment=self.increment, downsample_ratio=self.downsample_ratio, start_imu=self.start_imu)
            for df in self.train_stack_df]
        self.eval_stack = [
            PamapDataset(df, time_steps=self.time_steps, lag=self.lag, transform=self.transform,
                         increment=self.increment, downsample_ratio=self.downsample_ratio, start_imu=self.start_imu)
            for df in self.eval_stack_df]
        self.train_ds = PamapConcatRandomPairedWrap(ConcatDataset(self.train_stack), lag=self.lag,
                                                    overlap_range=self.overlaps)
        self.eval_ds = PamapConcatRandomPairedWrap(ConcatDataset(self.eval_stack), lag=self.lag,
                                                   overlap_range=self.overlaps)

    def update_transform(self, transform: Optional[Callable[[Dict[str, np.array]], Dict[str, np.array]]]):
        """
        Update the transformation function for the dataset.
        :param transform: New transformation function.
        """
        self.transform = transform
        if self.train_stack is not None:
            for ds in self.train_stack:
                ds.update_transform(transform)
        if self.eval_stack is not None:
            for ds in self.eval_stack:
                ds.update_transform(transform)

    def train_dataloader(self) -> DataLoader:
        """
        Returns a DataLoader for the training dataset.
        :return: DataLoader for training data.
        """
        if self.train_ds is None:
            raise ValueError("Train stack is not initialized. Call setup() first.")
        return DataLoader(self.train_ds, batch_size=self.batch_size, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        """
        Returns a DataLoader for the evaluation dataset.
        :return: DataLoader for evaluation data.
        """
        if self.eval_ds is None:
            raise ValueError("Eval stack is not initialized. Call setup() first.")
        return DataLoader(self.eval_ds, batch_size=self.batch_size, shuffle=False)


class PamapDataset(Dataset):
    def __init__(self, df: pd.DataFrame, time_steps: int, lag: int, increment: int = 1, downsample_ratio=1,
                 transform: Optional[Callable[[Dict[str, np.array]], Dict[str, np.array]]] = None,
                 start_imu: Optional[List[int]] = None):
        """
        TimeStep is number of subtime steps that are grouped into a single timestep.
        Lag is number of grouped time steps to look back for each prediction.
        :param df:
        :param time_steps:
        :param lag:
        :param transform:
        """
        self.df = df
        self.time_steps = time_steps
        self.lag = lag
        self.transform = transform
        self.row_required = time_steps * lag
        self.increment = increment
        self.downsample_ratio = downsample_ratio
        self.estimated_sample_per_lag, remain = divmod(self.time_steps, self.downsample_ratio)
        assert remain == 0, "downsample_ratio must divide time_steps"
        self.start_imu = [3, 20, 37] if start_imu is None else start_imu

    def __len__(self) -> int:
        return (len(self.df) - self.row_required) // (self.time_steps * self.increment) + 1

    @staticmethod
    def _clean_and_mask(arr: np.ndarray):
        mask = np.isfinite(arr).all(axis=-1, keepdims=True).astype(arr.dtype)
        arr_clean = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        return arr_clean, mask

    def group_data(self, frame: pd.DataFrame) -> Tuple[Dict[str, np.array], Dict[str, np.array]]:
        """
        Output shapes
        -------------
        heart_rate : (lag, time_steps // ratio * 1,       1)
        imu_temp   : (lag, time_steps // ratio * 3,       1)
        imu_3d_acc : (lag, time_steps // ratio * 3,       3)
        imu_3d_gyro: (lag, time_steps // ratio * 3,       3)
        imu_3d_mag : (lag, time_steps // ratio * 3,       3)
        """
        data = frame.to_numpy(copy=False).reshape(self.lag, self.time_steps, -1)
        data = data[:, ::self.downsample_ratio, :]
        y = data[:, 0, 1].reshape(self.lag, -1, 1)

        heart_rate = data[..., 2].reshape(self.lag * self.estimated_sample_per_lag, -1, 1)

        starts, block = self.start_imu, 17
        imus = np.stack([data[..., s:s + block] for s in starts], axis=2)  # shape (
        imu_temp = imus[..., 0:1].reshape(self.lag * self.estimated_sample_per_lag, -1, 1)

        acc_hi = imus[..., 1:4]
        # acc_lo = imus[..., 4:7]
        acc = np.concatenate((acc_hi,), axis=-2).reshape(self.lag * self.estimated_sample_per_lag, -1, 3)

        gyro = imus[..., 7:10].reshape(self.lag * self.estimated_sample_per_lag, -1, 3)
        mag = imus[..., 10:13].reshape(self.lag * self.estimated_sample_per_lag, -1, 3)

        heart_rate, heart_rate_mask = self._clean_and_mask(heart_rate)
        imu_temp, imu_temp_mask = self._clean_and_mask(imu_temp)
        acc, acc_mask = self._clean_and_mask(acc)
        gyro, gyro_mask = self._clean_and_mask(gyro)
        mag, mag_mask = self._clean_and_mask(mag)

        heart_rate_ = np.concatenate((heart_rate, heart_rate_mask), axis=-1)
        imu_temp_ = np.concatenate((imu_temp, imu_temp_mask), axis=-1)
        acc_ = np.concatenate((acc, acc_mask), axis=-1)
        gyro_ = np.concatenate((gyro, gyro_mask), axis=-1)
        mag_ = np.concatenate((mag, mag_mask), axis=-1)

        y_ = {"activity_id": y}
        x_ = {
            "heart_rate": heart_rate_,
            "imu_temp": imu_temp_,
            "imu_3d_acc": acc_,
            "imu_3d_gyro": gyro_,
            "imu_3d_mag": mag_,
        }
        if self.transform:
            x_ = self.transform(x_)

        x_ = {k: v.reshape(self.lag, -1, *v.shape[-1:]) for k, v in x_.items()}
        return x_, y_

    def __getitem__(self, idx: int) -> Tuple[Tuple, Tuple]:
        if idx >= len(self):
            raise IndexError(f"Index {idx} out of bounds for dataset of length {len(self)}")
        idx = idx * self.increment
        start_idx = idx * self.time_steps
        end_idx = start_idx + self.row_required
        data_slice = self.df.iloc[start_idx:end_idx]
        try:
            x_chunk, y_chunk = self.group_data(data_slice)
        except ValueError as e:
            raise ValueError(f"Data slice with idx {idx}, from index {start_idx} to {end_idx} is not valid: {e}")

        return tuple(x.astype('f4') for x in x_chunk.values()), tuple(y.astype('f4') for y in y_chunk.values())

    def update_transform(self, transform: Optional[Callable[[Dict[str, np.array]], Dict[str, np.array]]]):
        """
        Update the transformation function for the dataset.
        :param transform: New transformation function.
        """
        self.transform = transform


class PamapConcatRandomPairedWrap(Dataset):
    # Accept ConcatDataset do some special get
    def __init__(self, concatenate_dataset: ConcatDataset, lag: int, overlap_range: float = 0.3):
        """
        Overlap range is number of lag must contain in end_sample
        :param concatenate_dataset:
        :param lag:
        :param overlap_range:
        """
        self.ds_concat = concatenate_dataset
        self.lag = lag
        self.range_start = int(lag * overlap_range)

    def __len__(self) -> int:
        return len(self.ds_concat)

    def __getitem__(self, idx: int) -> Tuple[Tuple, Tuple]:
        end_sample = self.ds_concat[idx]
        random_idx = np.random.randint(0, len(self.ds_concat) - 1)
        if random_idx == idx:
            random_idx = random_idx + 1
        random_sample = self.ds_concat[random_idx]
        x_es, y_es = end_sample
        x_rs, y_rs = random_sample

        # get start end range
        start_p = np.random.randint(self.range_start, self.lag)
        end_p = start_p + self.lag
        # concat each elements along lags under x_es, x_rs pairs
        x_concat = tuple(np.concatenate([xr, xe])[start_p:end_p] for xe, xr in zip(x_es, x_rs))
        y_concat = tuple(np.concatenate([yr, ye])[start_p:end_p] for ye, yr in zip(y_es, y_rs))
        return x_concat, y_concat


class PamapEnhancement(DictRandomEnhancement):
    def __call__(self, data: Dict[str, np.array]) -> Dict[str, np.array]:
        """
        Apply random enhancements to the data.
        :param data: Dictionary containing the data to enhance.
        :return: Enhanced data dictionary.
        """
        # Apply vector augmentation to each key in the data
        return {
            k: self.vector_augmentation(
                v,
                noise_strength=self.noise_strength,
                abnormal_noise_strength=self.abnormal_noise_strength,
                static_noise=self.static_offset
            ) for k, v in data.items()
        }
