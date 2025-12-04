import logging
import sys
from typing import Literal
from unittest import TestCase

import torch
from torch import nn

from DLTransformer.Model.AttentionModels import WarpedCasualSelfAttention, Decoder, AttentionFFN, AttentionPoolingLayer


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


class TestWarpedCasualSelfAttention(LogTester):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.batch_size = 2
        self.time_series = 13
        self.embed_dim = 3
        self.query_ratio = 5
        self.kv_heads = 7
        self.attn_embed_dim = 22

    def generate_model(self):
        return WarpedCasualSelfAttention(
            embed_dim=self.embed_dim,
            query_ratio=self.query_ratio,
            kv_heads=self.kv_heads,
            attn_embed_dim=self.attn_embed_dim
        )

    def generate_input(self):
        return torch.randn(self.batch_size, self.time_series, self.embed_dim)

    def test_a_forward(self):
        self.logger.info("Test Wrapped Casual Self Attention without a mask")
        model = self.generate_model()
        x = self.generate_input()
        output = model(x)
        self.logger.info(output.shape)
        self.assertEqual(output.shape, (self.batch_size, self.time_series, self.embed_dim))
        self.logger.info("Test Finished")

    def test_b_forward(self):
        """
        Test Wrapped Casual Self Attention with a mask
        """
        self.logger.info("Test Wrapped Casual Self Attention with a mask")
        model = self.generate_model()
        x = self.generate_input()
        mask = torch.ones_like(x).bool()[..., 0]
        output = model(x, mask)
        self.logger.info(output.shape)
        self.assertEqual(output.shape, (self.batch_size, self.time_series, self.embed_dim))
        self.logger.info("Test Finished")


class TestAttentionFFN(LogTester):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.batch_size = 2
        self.time_series = 13
        self.d_model = 5
        self.d_ff = 7
        self.module_count = 3
        self.qk_size = 11
        self.heads = 17

    def generate_model(self):
        return AttentionFFN(
            d_model=self.d_model,
            d_ff=self.d_ff,
            module_count=self.module_count,
            heads=self.heads,
            qk_size=self.qk_size
        )

    def generate_input(self):
        list_to_return = []
        for _ in range(self.module_count):
            list_to_return.append(torch.randn(self.batch_size, self.time_series, self.d_model))
        return list_to_return

    def test_a_forward(self):
        """
        Test AttentionFFN
        """
        self.logger.info("Test AttentionFFN")
        model = self.generate_model()
        x = self.generate_input()
        output = model(x)
        for i in range(self.module_count):
            self.logger.info(output[i].shape)
            self.assertEqual(output[i].shape, (self.batch_size, self.time_series, self.d_model))
        self.logger.info("Test Finished")


class TestDecoder(LogTester):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.batch_size = 23
        self.time_series = 29
        self.embed_dim = 19
        self.num_heads = 5
        self.d_ff = 17
        self.query_ratio = 7
        self.attn_embed_dim = 26
        self.modules_count = 3
        self.ffn_qk_size = 11
        self.heads = 2

    def generate_model(self, time_sequence_method: Literal["transformer", "lstm"] = "transformer"):
        return Decoder(
            embed_dim=self.embed_dim,
            num_heads=self.num_heads,
            d_ff=self.d_ff,
            query_ratio=self.query_ratio,
            attn_embed_dim=self.attn_embed_dim,
            modules_count=self.modules_count,
            ffn_qk_size=self.ffn_qk_size,
            ffn_heads=self.heads,
            time_sequence_method=time_sequence_method
        )

    def generate_input(self):
        list_to_return = []
        for _ in range(self.modules_count):
            list_to_return.append(torch.randn(self.batch_size, self.time_series, self.embed_dim))
        return list_to_return

    def test_a_forward(self):
        """
        Test Decoder
        """
        self.logger.info("Test Decoder")
        model = self.generate_model()
        x = self.generate_input()
        output = model(x)
        for i in range(self.modules_count):
            self.logger.info(output[i].shape)
            self.assertEqual(output[i].shape, (self.batch_size, self.time_series, self.embed_dim))
        self.logger.info("Test Finished")

    def test_b_forward(self):
        """
        Test Decoder with masks
        """
        self.logger.info("Test Decoder with masks")
        model = self.generate_model()
        x = self.generate_input()
        mask = [torch.ones_like(x_i).bool()[..., 0] for x_i in x]
        output = model(x, mask)
        for i in range(self.modules_count):
            self.logger.info(output[i].shape)
            self.assertEqual(output[i].shape, (self.batch_size, self.time_series, self.embed_dim))
        self.logger.info("Test Finished")

    def test_c_forward(self):
        """
        Test Decoder
        """
        self.logger.info("Test Decoder")
        model = self.generate_model(time_sequence_method="lstm")
        x = self.generate_input()
        output = model(x)
        for i in range(self.modules_count):
            self.logger.info(output[i].shape)
            self.assertEqual(output[i].shape, (self.batch_size, self.time_series, self.embed_dim))
        self.logger.info("Test Finished")

    def test_d_forward(self):
        """
        Test Decoder with masks
        """
        self.logger.info("Test Decoder with masks")
        model = self.generate_model(time_sequence_method="lstm")
        x = self.generate_input()
        mask = [torch.ones_like(x_i).bool()[..., 0] for x_i in x]
        output = model(x, mask)
        for i in range(self.modules_count):
            self.logger.info(output[i].shape)
            self.assertEqual(output[i].shape, (self.batch_size, self.time_series, self.embed_dim))
        self.logger.info("Test Finished")


class TestAttentionPooling(LogTester):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.batch_size = 2
        self.time_series = 13
        self.embed_dim = 3

    def generate_model(self):
        return AttentionPoolingLayer(
            value_projection=nn.Identity(),
            gate_projection=nn.Linear(self.embed_dim, 1)
        )

    def generate_input(self):
        return torch.randn(self.batch_size, self.time_series, self.embed_dim)

    def generate_mask(self):
        mask = torch.zeros(self.batch_size, self.time_series).bool()
        # set first timestep of each batch to True
        mask[:, 0] = True
        return mask

    def test_a_forward(self):
        self.logger.info("Test AttentionPoolingLayer without a mask")
        model = self.generate_model()
        x = self.generate_input()
        output = model(x)
        self.logger.info(output.shape)
        self.assertEqual(output.shape, (self.batch_size, self.embed_dim))
        self.logger.info("Test Finished")

    def test_b_forward(self):
        self.logger.info("Test AttentionPoolingLayer with a mask")
        model = self.generate_model()
        x = self.generate_input()
        mask = self.generate_mask()
        output = model(x, mask) / 2
        self.logger.info(output.shape)
        self.assertEqual(output.shape, (self.batch_size, self.embed_dim))
        # since only first of each batch is True, output should match the first timestep since values projected are identity
        flag = torch.allclose(output, x[:, 0, :])
        self.assertTrue(flag)
        self.logger.info("Test Finished")
