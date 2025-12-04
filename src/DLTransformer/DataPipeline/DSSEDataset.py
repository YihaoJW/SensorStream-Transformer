import json
from pathlib import Path
from typing import Dict, Optional, Callable, Tuple, Iterable

import lightning as L
import numpy as np
import pandas as pd
from numpy import ndarray
from torch.utils.data import DataLoader, Dataset, ConcatDataset

from .DatasetTransformation import DictRandomEnhancement


class DSSEDataFactory(L.LightningDataModule):

    def __init__(self,
                 active_power_csv: Path,
                 reactive_power_csv: Path,
                 measured_voltage_mag_csv: Path,
                 measured_voltage_ang_csv: Path,
                 reference_voltage_mag_csv: Path,
                 reference_voltage_ang_csv: Path,
                 topology_json: Path,
                 topo_change_time: str,
                 batch_size: int = 16,
                 lag: int = 24,
                 transform: Optional[Callable[[Dict[str, np.array]], Dict[str, np.array]]] = None,
                 train_test_split: float = 0.8):
        super().__init__()
        self.val_dataset: Optional[Iterable[DSSEDataset]] = None
        self.train_dataset: Optional[DSSEDataset] = None
        self.active_power_csv = active_power_csv
        self.reactive_power_csv = reactive_power_csv
        self.measured_voltage_mag_csv = measured_voltage_mag_csv
        self.measured_voltage_ang_csv = measured_voltage_ang_csv
        self.reference_voltage_mag_csv = reference_voltage_mag_csv
        self.reference_voltage_ang_csv = reference_voltage_ang_csv
        self.topology_json = topology_json
        self.topo_change_time = topo_change_time
        self.x_data = None
        self.y_data = None
        self.timestamp = None
        self.lag = lag
        self.batch_size = batch_size
        self.transform = transform
        self.train_test_split = train_test_split
        self.cut: Optional[Tuple[int, int]] = None

    def prepare_data(self) -> None:
        # 1. Load Json
        with open(self.topology_json, 'r') as f:
            topology = json.load(f)
        bus_reference_ids = topology["base_voltage_magnitudes"]["ids"]  # Str ids of the buses
        bus_reference_values = topology["base_voltage_magnitudes"]["values"]

        # 2. Load CSVs references voltage mags
        reference_voltage_mag = pd.read_csv(self.reference_voltage_mag_csv, index_col=0, header=0)
        # Head is ids of the buses
        reference_voltage_ang = pd.read_csv(self.reference_voltage_ang_csv, index_col=0, header=0)

        # 3. Get the DataFrame’s column order (bus IDs)
        df_columns = reference_voltage_mag.columns.tolist()

        # 4. Map bus ID -> bus base value (in p.u.)
        bus_mapping = dict(zip(bus_reference_ids, bus_reference_values))

        # 5. Reorder bus base values to align with the DataFrame’s columns
        #    (this gives us a list of base p.u. values in the same order as the DataFrame’s columns)
        sorted_base_values = [bus_mapping[col] for col in df_columns]

        # 6. Normalize reference_voltage_mag by dividing each column by its base p.u. value
        #    One clean way is using a list comprehension or direct DataFrame division:
        normalized_voltage_mag = reference_voltage_mag.div(sorted_base_values, axis='columns')

        # get real and image part of the voltage
        voltage_mag_real = normalized_voltage_mag * np.cos(reference_voltage_ang)
        voltage_mag_imag = normalized_voltage_mag * np.sin(reference_voltage_ang)
        # create y reference as (T,C,2) numpy array
        y_reference = np.stack([voltage_mag_real.values, voltage_mag_imag.values], axis=-1)
        # create x as dict of two numpy arrays power/reactive power and voltage/angle
        # power array is (T,C,2) by stacking active and reactive power
        active_power = pd.read_csv(self.active_power_csv, index_col=0, header=0)
        reactive_power = pd.read_csv(self.reactive_power_csv, index_col=0, header=0)
        power = np.stack([active_power.values, reactive_power.values, np.ones_like(reactive_power.values)], axis=-1)
        # voltage is (T,C1+C2, 1) by concat voltage magnitude and angle(mag and angle has different columns and length)
        measured_voltage_mag = pd.read_csv(self.measured_voltage_mag_csv, index_col=0, header=0)
        measured_voltage_ang = pd.read_csv(self.measured_voltage_ang_csv, index_col=0, header=0)
        voltage = np.concatenate([measured_voltage_mag.values, measured_voltage_ang.values], axis=-1)
        voltage = np.stack([voltage, np.ones_like(voltage)], axis=-1)
        self.x_data = {"power": power, "voltage": voltage}
        self.y_data = {"reference": y_reference}
        self.timestamp = pd.to_datetime(reference_voltage_mag.index)

    def update_transform(self, transform: Optional[Callable[[Dict[str, np.array]], Dict[str, np.array]]]):
        if self.train_dataset is not None:
            self.train_dataset.update_transform(transform)
        if self.val_dataset is not None:
            for ds in self.val_dataset:
                ds.update_transform(transform)
        self.transform = transform

    def setup(self, stage: str = None) -> None:
        # using self.timestamp (pd index) and topo_change_time to figure out topo1 range and topo2 range
        timestamps = pd.to_datetime(self.timestamp)
        topo_change_time = pd.to_datetime(self.topo_change_time)
        idx_topo1 = sum(timestamps < topo_change_time)
        total_len = len(timestamps)
        # train_test_split
        # test from 0~0.2 of topo1 and 0.8~1 of topo2
        # train in the middle
        cut_1 = int(idx_topo1 * (1 - self.train_test_split))
        cut_2 = int(idx_topo1 + (total_len - idx_topo1) * self.train_test_split)
        self.cut = (cut_1, cut_2)
        x_train = {k: v[self.cut[0]:self.cut[1]] for k, v in self.x_data.items()}
        y_train = {k: v[self.cut[0]:self.cut[1]] for k, v in self.y_data.items()}
        self.train_dataset = DSSEDataset(x_data=x_train, y_data=y_train, lags=self.lag, transform=self.transform)

        # load begin to cut_1 and cut_2 to end
        x_train_1 = {k: v[:self.cut[0]] for k, v in self.x_data.items()}
        y_train_1 = {k: v[:self.cut[0]] for k, v in self.y_data.items()}
        x_train_2 = {k: v[self.cut[1]:] for k, v in self.x_data.items()}
        y_train_2 = {k: v[self.cut[1]:] for k, v in self.y_data.items()}

        ds1 = DSSEDataset(x_data=x_train_1, y_data=y_train_1, lags=self.lag, transform=self.transform)
        ds2 = DSSEDataset(x_data=x_train_2, y_data=y_train_2, lags=self.lag, transform=self.transform)
        self.val_dataset = [ds1, ds2]

    def train_dataloader(self) -> DataLoader:
        # load between cut_1 and cut_2
        return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        concat_ds = ConcatDataset(self.val_dataset)
        return DataLoader(concat_ds, batch_size=self.batch_size, shuffle=False)


class DSSEDataset(Dataset):
    def __init__(self,
                 x_data: Dict[str, ndarray[float]],
                 y_data: Dict[str, ndarray[float]],
                 lags: int = 24,
                 transform: Optional[Callable[[Dict[str, np.array]], Dict[str, np.array]]] = None, ):
        self.x_data = x_data
        self.y_data = y_data
        assert len(self.x_data['power']) == len(self.x_data['voltage']) == len(self.y_data['reference'])
        assert len(self.x_data['power']) > lags
        self.data_length = len(self.x_data['power'])
        self.transform = transform
        self.lags = lags

    def update_transform(self, transform: Optional[Callable[[Dict[str, np.array]], Dict[str, np.array]]]):
        self.transform = transform

    def __len__(self):
        return self.data_length - self.lags

    def get_idx_chunks(self, idx: int):
        return ({k: v[idx: idx + self.lags] for k, v in self.x_data.items()},
                {k: v[idx: idx + self.lags] for k, v in self.y_data.items()})

    def __getitem__(self, idx):
        x_chunk, y_chunk = self.get_idx_chunks(idx)

        if self.transform:
            x_chunk = self.transform(x_chunk)

        return tuple(x.astype('f4') for x in x_chunk.values()), tuple(x.astype('f4') for x in y_chunk.values())


class DSSEEnhancement(DictRandomEnhancement):
    def __call__(self, data: Dict[str, np.array]) -> Dict[str, np.array]:
        # everything in data need enhancement
        return {k: self.vector_augmentation(v,
                                            noise_strength=self.noise_strength,
                                            abnormal_noise_strength=self.abnormal_noise_strength,
                                            static_noise=self.static_offset) for k, v in data.items()}
