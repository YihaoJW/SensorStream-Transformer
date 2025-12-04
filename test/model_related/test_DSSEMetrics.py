import logging
import sys
from unittest import TestCase

import torch

from DLTransformer.training.DSSETraining import DSSEMetrics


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


class TestDSSEMetrics(LogTester):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.batch = 5
        self.time_series = 3
        self.channels = 7
        self.sub_channels = 2
        self.y = None
        self.y_hat = None

    def generate_input(self):
        if self.y is None:
            self.y = torch.randn(self.batch, self.time_series, self.channels, self.sub_channels)
            self.y[0, 0, 0, 0] = 0
            self.y[0, 0, 0, 1] = 0
        if self.y_hat is None:
            self.y_hat = torch.randn(self.batch, self.time_series, self.channels, self.sub_channels)

    def test_a_forward(self):
        self.logger.info("Test VoltageRMSE")
        metrics = DSSEMetrics.VoltageRMSE()
        self.generate_input()
        output = metrics(self.y_hat, self.y)
        # ic(self.y)
        # ic(self.y_hat)
        self.logger.info(output)
        self.logger.info("Test Finished")

    def test_b_forward(self):
        self.logger.info("Test VoltagePAE")
        metrics = DSSEMetrics.VoltagePAE()
        self.generate_input()
        output = metrics(self.y, self.y_hat)
        # ic(self.y)
        # ic(self.y_hat)
        self.logger.info(output)
        self.logger.info("Test Finished")
