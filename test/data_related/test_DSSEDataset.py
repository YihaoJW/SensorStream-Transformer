import logging
import os
import sys
from pathlib import Path
from unittest import TestCase

from icecream import ic

from DLTransformer.DataPipeline.DSSEDataset import DSSEDataFactory, DSSEEnhancement


class LogTester(TestCase):
    @classmethod
    def setUpClass(cls):
        # Create a custom logger
        cls.logger = logging.getLogger(__name__)
        cls.logger.setLevel(logging.INFO)

        # Create handler (stdout)
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(logging.INFO)

        # Create formatter and add it to the handler
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        handler.setFormatter(formatter)

        # Add the handler to the logger
        if not cls.logger.hasHandlers():
            cls.logger.addHandler(handler)


class TestDSSEFactory(LogTester):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.active_power_csv = Path(os.environ["ACTIVE_POWER_CSV"])
        self.reactive_power_csv = Path(os.environ["REACTIVE_POWER_CSV"])
        self.measured_voltage_angle_csv = Path(os.environ["MEASURED_VOLTAGE_ANGLE_CSV"])
        self.measured_voltage_magnitude_csv = Path(os.environ["MEASURED_VOLTAGE_MAGNITUDE_CSV"])
        self.reference_voltage_angle_csv = Path(os.environ["REFERENCE_VOLTAGE_ANGLE_CSV"])
        self.reference_voltage_magnitude_csv = Path(os.environ["REFERENCE_VOLTAGE_MAGNITUDE_CSV"])
        self.topology_json = Path(os.environ["TOPOLOGY_JSON"])
        self.topology_change_time = os.environ["TOPOLOGY_CHANGE_TIME"]
        self.batch_size = 2
        self.lag = 24

    def setUp(self):
        self.logger.info("Setting up the DataFactory")
        self.factory = DSSEDataFactory(
            active_power_csv=self.active_power_csv,
            reactive_power_csv=self.reactive_power_csv,
            measured_voltage_ang_csv=self.measured_voltage_angle_csv,
            measured_voltage_mag_csv=self.measured_voltage_magnitude_csv,
            reference_voltage_ang_csv=self.reference_voltage_angle_csv,
            reference_voltage_mag_csv=self.reference_voltage_magnitude_csv,
            topology_json=self.topology_json,
            batch_size=self.batch_size,
            lag=self.lag,
            topo_change_time=self.topology_change_time
        )
        self.augment = DSSEEnhancement(
            mask_enable_prob=1,
            additional_noise_enable_prob=1,
            abnormal_noise_enable_prob=1,
        )

    def test_a_getitem(self):
        self.logger.info("Test getitem with batch size 2, with no transform")
        self.factory.prepare_data()
        self.factory.setup()
        training_dataloader = self.factory.train_dataloader()
        validation_dataloader = self.factory.val_dataloader()
        ic(len(training_dataloader))
        ic(len(validation_dataloader))
        training_data_next = next(iter(training_dataloader))
        validation_data_next = next(iter(validation_dataloader))
        ic(len(training_data_next))
        x, y = training_data_next
        p, v = x
        y = y[0]
        ic(p.shape)
        ic(v.shape)
        ic(y.shape)
        ic(p.dtype)
        ic(v.dtype)
        # ic(x['power'].shape)
        # ic(x['voltage'].shape)
        # ic(y['reference'].shape)
        self.logger.info("Test Finished")

    def test_b_augment(self):
        self.logger.info("Test getitem with batch size 10, with transform")
        self.factory.prepare_data()
        self.factory.setup()
        self.factory.update_transform(self.augment)
        self.factory.update_transform(self.augment)
        training_dataloader = self.factory.train_dataloader()
        validation_dataloader = self.factory.val_dataloader()
        training_data_next = next(iter(training_dataloader))
        ic(len(training_data_next))
        x, y = training_data_next
        p, v = x
        y = y[0]
        ic(p.shape)
        ic(v.shape)
        ic(y.shape)
        ic(p.dtype)
        ic(v.dtype)
        self.logger.info("Test Finished")
