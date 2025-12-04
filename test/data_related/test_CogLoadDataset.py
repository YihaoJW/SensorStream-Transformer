import logging
import os
import sys
from pathlib import Path
from unittest import TestCase

from icecream import ic

from DLTransformer.DataPipeline.CogLoadDataset import CogLoadDataFactory, CogLoadDataEnhancement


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


class TestCogLoadDataFactory(LogTester):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.msgpack_g1_dir = Path(os.environ["MSGPACK_G1_DIR"])
        self.msgpack_g2_dir = Path(os.environ["MSGPACK_G2_DIR"])
        self.msgpack_g1_g2_dir = Path(os.environ["MSGPACK_G1_G2_DIR"])
        self.batch_size = 2

    def setUp(self):
        self.logger.info("Setting up the DataFactory")
        self.factory = CogLoadDataFactory(self.msgpack_g1_dir, 0, self.batch_size)
        self.factory.prepare_data()
        self.data_augment = CogLoadDataEnhancement(
            mask_enable_prob=1,
            additional_noise_enable_prob=1,
            abnormal_noise_enable_prob=1,
        )

    def test_a_getitem(self):
        self.logger.info("Test getitem with batch size 10, with no transform")
        self.factory.setup()
        training_dataloader = self.factory.train_dataloader()
        validation_dataloader = self.factory.val_dataloader()
        ic(len(training_dataloader))
        ic(len(validation_dataloader))
        for idx, (x, y) in enumerate(training_dataloader):
            ic(idx)
            acc, ppg, temp, eda, mask = x
            ic(acc.shape)
            ic(ppg.shape)
            ic(temp.shape)
            ic(eda.shape)
            ic(mask.shape)
            # ic(mask)
            # ic(y)
            if idx > 20:
                break
        self.logger.info("Test Finished")

    def test_b_augment(self):
        self.logger.info("Test getitem with batch size 10, with transform")
        self.factory.setup()
        self.factory.update_transform(self.data_augment)
        self.factory.update_transform(self.data_augment)
        training_dataloader = self.factory.train_dataloader()
        validation_dataloader = self.factory.val_dataloader()
        training_data_next = next(iter(training_dataloader))
        ic(len(training_data_next))
        x, y = training_data_next
        acc, ppg, temp, eda, mask = x
        ic(acc.shape)
        ic(ppg.shape)
        ic(temp.shape)
        ic(eda.shape)
        ic(mask.shape)
        ic(mask)
        ic(y)
        self.logger.info("Test Finished")
