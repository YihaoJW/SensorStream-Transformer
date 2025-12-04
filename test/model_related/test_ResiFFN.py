import logging
import sys
from unittest import TestCase

import torch

from DLTransformer.Model.ResiFFN import ResidualFFNCore, ResidualFFN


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


class TestResidualFFNCore(LogTester):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.batch_size = 2
        self.time_series = 13
        self.d_model = 5
        self.d_ff = 7
        self.dropout = 0.1

    def generate_model(self, deep_norm=None):
        return ResidualFFNCore(
            d_model=self.d_model,
            d_ff=self.d_ff,
            dropout=self.dropout,
            deep_norm=deep_norm
        )

    def generate_input(self):
        return torch.randn(self.batch_size, self.time_series, self.d_model)

    def test_a_forward_without_deep_norm(self):
        """
        Test ResidualFFNCore without deep_norm
        """
        self.logger.info("Test ResidualFFNCore without deep_norm")
        model = self.generate_model()
        x = self.generate_input()
        output = model(x)
        self.logger.info(output.shape)
        self.assertEqual(output.shape, (self.batch_size, self.time_series, self.d_model))
        self.logger.info("Test Finished")

    def test_b_forward_with_deep_norm(self):
        """
        Test ResidualFFNCore with deep_norm
        """
        self.logger.info("Test ResidualFFNCore with deep_norm")
        deep_norm = {'alpha': 0.8, 'beta': 1.2}
        model = self.generate_model(deep_norm=deep_norm)
        x = self.generate_input()
        output = model(x)
        self.logger.info(output.shape)
        self.assertEqual(output.shape, (self.batch_size, self.time_series, self.d_model))
        self.logger.info("Test Finished")


class TestResidualFFN(LogTester):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.batch_size = 2
        self.time_series = 13
        self.input_dim = 7
        self.output_dim = 11
        self.layers_count = 5
        self.d_model = 17
        self.d_ff = 21
        self.dropout = 0.1

    def generate_model(self, deep_norm=None):
        return ResidualFFN(
            input=self.input_dim,
            output=self.output_dim,
            layers_count=self.layers_count,
            d_model=self.d_model,
            d_ff=self.d_ff,
            dropout=self.dropout,
            deep_norm=deep_norm
        )

    def generate_input(self):
        return torch.randn(self.batch_size, self.time_series, self.input_dim)

    def test_a_forward_without_deep_norm(self):
        """
        Test ResidualFFN without deep_norm
        """
        self.logger.info("Test ResidualFFN without deep_norm")
        model = self.generate_model()
        x = self.generate_input()
        output = model(x)
        self.logger.info(output.shape)
        self.assertEqual(output.shape, (self.batch_size, self.time_series, self.output_dim))
        self.logger.info("Test Finished")

    def test_b_forward_with_deep_norm(self):
        """
        Test ResidualFFN with deep_norm
        """
        self.logger.info("Test ResidualFFN with deep_norm")
        deep_norm = {'alpha': 0.8, 'beta': 1.2}
        model = self.generate_model(deep_norm=deep_norm)
        x = self.generate_input()
        output = model(x)
        self.logger.info(output.shape)
        self.assertEqual(output.shape, (self.batch_size, self.time_series, self.output_dim))
        self.logger.info("Test Finished")
