import logging
import os
import sys
from pathlib import Path
from unittest import TestCase

from icecream import ic

from DLTransformer.DataPipeline.RoomOccDataset import RoomOccupancyDataFactory, RoomOccupancyEnhancement, \
    RoomOccupancyImputationFactory, RoomOccupancyI2EFactory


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
        # set global logging to DEBUG
        logging.basicConfig(level=logging.INFO)


class TestRoomOccDataFactory(LogTester):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ROOM_OCC_CSVS_DIR = Path(os.environ["ROOM_OCC_CSVS_DIR"])
        self.batch_size = 2
        self.lag = 240
        self.input_features = ["Temp", "Light", "Sound", "CO2", "PIR"]

    def setUp(self):
        self.logger.info("Setting up the DataFactory")
        self.factory = RoomOccupancyDataFactory(
            room_occ_csvs_dir=self.ROOM_OCC_CSVS_DIR,
            batch_size=self.batch_size,
            lag=self.lag,
            input_features=self.input_features
        )
        self.augment = RoomOccupancyEnhancement(
            mask_enable_prob=1,
            additional_noise_enable_prob=1,
            abnormal_noise_enable_prob=1,
            mask_ratio=0.4,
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
        shapes_x = [v.shape for k, v in x]
        self.assertEqual(len(x), len(self.input_features))
        y = y[0]
        ic(shapes_x)
        # ic(x['power'].shape)
        # ic(x['voltage'].shape)
        # ic(y['reference'].shape)
        ic(y.shape)
        self.logger.info("Test Finished")

    def test_b_augment(self):
        self.logger.info("Test getitem with batch size 2, with transform")
        self.factory.prepare_data()
        self.factory.setup()
        self.factory.update_transform(self.augment)
        self.factory.update_transform(self.augment)
        training_dataloader = self.factory.train_dataloader()
        validation_dataloader = self.factory.val_dataloader()
        training_data_next = next(iter(training_dataloader))
        validation_data_next = next(iter(validation_dataloader))

        ic(len(training_data_next))
        x, y = training_data_next
        self.assertEqual(len(x), len(self.input_features))
        shapes_x = [v.shape for k, v in x]
        y = y[0]
        ic(shapes_x)
        ic(y.shape)

        ic(len(validation_data_next))
        x, y = validation_data_next
        self.assertEqual(len(x), len(self.input_features))
        shapes_x = [v.shape for k, v in x]
        y = y[0]
        ic(shapes_x)
        ic(y.shape)
        self.logger.info("Test Finished")


class TestRoomOccImputationDataFactory(LogTester):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ROOM_OCC_CSVS_DIR = Path(os.environ["ROOM_OCC_CSVS_DIR"])
        self.batch_size = 2
        self.lag = 240
        self.input_features = ["Temp", "Light", "Sound", "CO2", "PIR"]

    def setUp(self):
        self.logger.info("Setting up the DataFactory")
        self.factory = RoomOccupancyImputationFactory(
            room_occ_csvs_dir=self.ROOM_OCC_CSVS_DIR,
            batch_size=self.batch_size,
            lag=self.lag,
            input_features=self.input_features
        )
        self.augment = RoomOccupancyEnhancement(
            mask_enable_prob=1,
            additional_noise_enable_prob=1,
            abnormal_noise_enable_prob=1,
            mask_ratio=0.4,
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
        self.assertEqual(len(x), len(self.input_features))
        shapes_x = [v.shape for v in x]
        shapes_y = [v.shape for v in y]
        ic(shapes_x)
        ic(shapes_y)
        self.logger.info("Test Finished")

    def test_b_augment(self):
        self.logger.info("Test getitem with batch size 2, with transform")
        self.factory.prepare_data()
        self.factory.setup()
        self.factory.update_transform(self.augment)
        self.factory.update_transform(self.augment)
        training_dataloader = self.factory.train_dataloader()
        validation_dataloader = self.factory.val_dataloader()
        training_data_next = next(iter(training_dataloader))
        ic(len(training_data_next))
        x, y = training_data_next
        self.assertEqual(len(x), len(self.input_features))
        shapes_x = [v.shape for v in x]
        shapes_y = [v.shape for v in y]
        ic(shapes_x)
        ic(shapes_y)
        self.logger.info("Test Finished")


class TestRoomOccI2EDataFactory(LogTester):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ROOM_OCC_CSVS_DIR = Path(os.environ["ROOM_OCC_CSVS_DIR"])
        self.batch_size = 2
        self.lag = 240
        self.input_features = ["Temp", "Light", "Sound", "CO2", "PIR"]

    def setUp(self):
        self.logger.info("Setting up the DataFactory")
        self.factory = RoomOccupancyI2EFactory(
            room_occ_csvs_dir=self.ROOM_OCC_CSVS_DIR,
            batch_size=self.batch_size,
            lag=self.lag,
            input_features=self.input_features
        )
        self.augment = RoomOccupancyEnhancement(
            mask_enable_prob=1,
            additional_noise_enable_prob=1,
            abnormal_noise_enable_prob=1,
            mask_ratio=0.4,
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
        self.assertEqual(len(x), len(self.input_features))
        shapes_x = [v.shape for v in x]
        shapes_y = [v.shape for v in y]
        ic(shapes_x)
        ic(shapes_y)
        self.logger.info("Test Finished")

    def test_b_augment(self):
        self.logger.info("Test getitem with batch size 2, with transform")
        self.factory.prepare_data()
        self.factory.setup()
        self.factory.update_transform(self.augment)
        self.factory.update_transform(self.augment)
        training_dataloader = self.factory.train_dataloader()
        validation_dataloader = self.factory.val_dataloader()
        training_data_next = next(iter(training_dataloader))
        ic(len(training_data_next))
        x, y = training_data_next
        self.assertEqual(len(x), len(self.input_features))
        shapes_x = [v.shape for v in x]
        shapes_y = [v.shape for v in y]
        ic(shapes_x)
        ic(shapes_y)
        self.logger.info("Test Finished")
