import logging
from pathlib import Path
from typing import Dict, Optional, Callable, Iterable, List, Set, Union

import lightning as L
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, Dataset, ConcatDataset

from .DatasetTransformation import DictRandomEnhancement


class RoomOccupancyDataFactory(L.LightningDataModule):

    def __init__(self,
                 room_occ_csvs_dir: Path,
                 batch_size: int = 16,
                 lag: int = 240,
                 transform: Optional[Callable[[Dict[str, np.array]], Dict[str, np.array]]] = None,
                 train_test_split: float = 0.8,
                 input_features: Optional[Union[Set[str], List[str]]] = None):
        super().__init__()
        self.train_dataset: Optional[Iterable[RoomOccupancyDataset]] = None
        self.val_dataset: Optional[Iterable[RoomOccupancyDataset]] = None
        self.room_occ_csvs_dir = room_occ_csvs_dir
        self.batch_size = batch_size
        self.lag = lag
        self.transform = transform
        self.train_test_split: float = train_test_split
        self.datas = []
        self.train_datasets: List[RoomOccupancyDataset] = []
        self.val_datasets: List[RoomOccupancyDataset] = []
        default_order = ['Temp', 'Light', 'Sound', 'CO2', 'PIR']
        if input_features is None:
            self.input_features = ['Temp', 'Light', 'Sound', 'CO2', 'PIR']
        else:
            # validate input_features in the with in ['Temp', 'Light', 'Sound', 'CO2', 'PIR']
            # convert to set if input_features is list
            if isinstance(input_features, list):
                input_features = set(input_features)
            assert input_features.issubset({'Temp', 'Light', 'Sound', 'CO2', 'PIR'}), \
                "input_features must be subset of {'Temp', 'Light', 'Sound', 'CO2', 'PIR'}"
            self.input_features = [feature for feature in default_order if feature in input_features]

        logging.info(f"Input features: {self.input_features}")

        # Tiny data, load all data at once (assume data is very small)
        room_occ_csvs = list(self.room_occ_csvs_dir.glob("*.csv"))
        room_occ_csvs.sort()
        room_occ_csvs_list = [pd.read_csv(csv, index_col=0, header=[0, 1]) for csv in room_occ_csvs]
        # init data (assume data is very small)
        for csv in room_occ_csvs_list:
            temp_data = np.expand_dims(csv['Temp'].values, axis=-1)
            light_data = np.expand_dims(csv['Light'].values, axis=-1)
            sound_data = np.expand_dims(csv['Sound'].values, axis=-1)
            co2_data = np.expand_dims(csv['CO2'].values, axis=-1)
            pir_data = np.expand_dims(csv['PIR'].values, axis=-1)
            y_data = np.expand_dims(csv['Room_Occupancy_Count'].values, axis=-1)
            data = {
                'Temp': np.concatenate((temp_data, np.ones_like(temp_data)), axis=-1).astype(np.float32),
                'Light': np.concatenate((light_data, np.ones_like(light_data)), axis=-1).astype(np.float32),
                'Sound': np.concatenate((sound_data, np.ones_like(sound_data)), axis=-1).astype(np.float32),
                'CO2': np.concatenate((co2_data, np.ones_like(co2_data)), axis=-1).astype(np.float32),
                'PIR': np.concatenate((pir_data, np.ones_like(pir_data)), axis=-1).astype(np.float32),
                'Room_Occupancy_Count': y_data.astype(np.int64)
            }
            self.datas.append(data)

    # def prepare_data(self) -> None:
    #     """
    #     This method is used to perform operations that might make the data ready for the next steps.
    #     No need to return anything.
    #     :return:
    #     """
    #     pass

    def update_transform(self, transform: Optional[Callable[[Dict[str, np.array]], Dict[str, np.array]]]):
        for dataset in self.train_datasets:
            dataset.update_transform(transform)
        for dataset in self.val_datasets:
            dataset.update_transform(transform)

    @staticmethod
    def get_core_ds():
        return RoomOccupancyDataset

    def setup(self, stage: Optional[str] = None):
        # for data in self.datas:
        #     train_size = int(len(data['Room_Occupancy_Count']) * self.train_test_split)
        #     train_data = {k: v[:train_size] for k, v in data.items()}
        #     val_data = {k: v[train_size:] for k, v in data.items()}
        #     train_dataset = RoomOccupancyDataset(train_data, self.lag, self.transform, self.input_features)
        #     val_dataset = RoomOccupancyDataset(val_data, self.lag, self.transform, self.input_features)
        #     self.train_datasets.append(train_dataset)
        #     self.val_datasets.append(val_dataset)
        train_num = int(len(self.datas) * self.train_test_split)
        for i, data in enumerate(self.datas):
            if i < train_num:
                train_dataset = self.get_core_ds()(data, self.lag, self.transform, self.input_features)
                self.train_datasets.append(train_dataset)
            else:
                val_dataset = self.get_core_ds()(data, self.lag, self.transform, self.input_features)
                self.val_datasets.append(val_dataset)

    def train_dataloader(self) -> DataLoader:
        return DataLoader(ConcatDataset(self.train_datasets), batch_size=self.batch_size, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        return DataLoader(ConcatDataset(self.val_datasets), batch_size=self.batch_size, shuffle=False)


class RoomOccupancyDataset(Dataset):

    def __init__(self,
                 room_occ_data: Dict[str, np.array],
                 lags: int = 240,
                 transform: Optional[Callable[[Dict[str, np.array]], Dict[str, np.array]]] = None,
                 input_feature_list: Optional[List[str]] = None):
        self.room_occ_data = room_occ_data
        self.lags = lags
        self.transform = transform
        self.data_length = len(self.room_occ_data['Room_Occupancy_Count'])
        assert self.data_length > self.lags, "Data must be larger than lags"
        if input_feature_list is None:
            self.input_feature_list = ['Temp', 'Light', 'Sound', 'CO2', 'PIR']
        else:
            self.input_feature_list = input_feature_list

    def __len__(self):
        return self.data_length - self.lags + 1

    def get_idx_chunks(self, idx):
        return {k: v[idx: idx + self.lags] for k, v in self.room_occ_data.items()}

    def __getitem__(self, idx):
        data = self.get_idx_chunks(idx)
        x_data = {k: data[k] for k in self.input_feature_list}
        y_data = {
            'Room_Occupancy_Count': data['Room_Occupancy_Count']
        }
        if self.transform is not None:
            x_data = self.transform(x_data)
        return tuple(x for x in x_data.values()), tuple(y for y in y_data.values())

    def update_transform(self, transform: Optional[Callable[[Dict[str, np.array]], Dict[str, np.array]]]):
        self.transform = transform


class RoomOccupancyImputationFactory(RoomOccupancyDataFactory):
    @staticmethod
    def get_core_ds():
        return RoomOccupancyImputationDataset


class RoomOccupancyI2EFactory(RoomOccupancyDataFactory):
    @staticmethod
    def get_core_ds():
        return RoomOccupancyI2E


class RoomOccupancyImputationDataset(RoomOccupancyDataset):
    def __getitem__(self, idx):
        data = self.get_idx_chunks(idx)
        x_data = {k: data[k] for k in self.input_feature_list}
        # y need remove mask [T, B, C1, C2] -> [T, B, C1, C2 -1]
        y_data = {k: data[k][:, :, :-1] for k in self.input_feature_list}
        if self.transform is not None:
            x_data = self.transform(x_data)
        return tuple(x_data[name] for name in self.input_feature_list), tuple(
            y_data[name] for name in self.input_feature_list)


class RoomOccupancyI2E(RoomOccupancyDataset):
    def __getitem__(self, idx):
        data = self.get_idx_chunks(idx)
        x_data = {k: data[k] for k in self.input_feature_list}
        # y need remove mask [T, B, C1, C2] -> [T, B, C1, C2 -1]
        y_data = {k: data[k][:, :, :-1] for k in self.input_feature_list}
        y_data_cata = {
            'Room_Occupancy_Count': data['Room_Occupancy_Count']
        }
        if self.transform is not None:
            x_data = self.transform(x_data)
        return tuple(x_data[name] for name in self.input_feature_list), tuple(
            y_data[name] for name in self.input_feature_list) + tuple(
            y_data_cata_val for y_data_cata_val in y_data_cata.values())


class RoomOccupancyEnhancement(DictRandomEnhancement):
    def __call__(self, data: Dict[str, np.array]) -> Dict[str, np.array]:
        # everything in data need enhancement
        return {k: self.vector_augmentation(v,
                                            noise_strength=self.noise_strength,
                                            abnormal_noise_strength=self.abnormal_noise_strength,
                                            static_noise=self.static_offset).astype(np.float32) for k, v in
                data.items()}
