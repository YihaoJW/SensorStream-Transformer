import logging
import sys
from unittest import TestCase

import torch

from DLTransformer.Model.AttentionModels import Decoder
from DLTransformer.Model.EstimationModel import (EstimationModel)
from DLTransformer.Model.FeatureEmbeddingLayers import AdvancedEmbeddingLayer, AdvancedOutputLayer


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


class TestAdvancedEmbeddingLayer(LogTester):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.batch_size = 2
        self.time_series = 13
        self.channel_size = 3
        self.channel_size2 = 5
        self.feature_embed_dim = 7
        self.channel_wise_embed_dim = 11

    def generate_model(self):
        return AdvancedEmbeddingLayer.from_config(
            feature_embed_dim=self.feature_embed_dim,
            channel_wised_embed_dim=self.channel_wise_embed_dim
        )

    def generate_input(self):
        return torch.randn(self.batch_size, self.time_series, self.channel_size, self.channel_size2)

    def test_forward(self):
        self.logger.info("Test Advanced Embedding Layer")
        model = self.generate_model()
        x = self.generate_input()
        output = model(x)
        self.logger.info(output.shape)
        self.assertEqual(output.shape, (self.batch_size, self.time_series, self.feature_embed_dim))
        self.logger.info("Test Finished")


class TestAdvancedOutputLayer(LogTester):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.batch_size = 2
        self.time_series = 13
        self.feature_embed_dim = 3
        self.channel_wise_embed_dim = 8
        self.output_dim = 5
        self.output_sub_dim = 7

    def generate_model(self):
        return AdvancedOutputLayer.from_config(
            output_dim=self.output_dim,
            output_sub_dim=self.output_sub_dim,
            channel_wised_dim=self.channel_wise_embed_dim,
        )

    def generate_input(self):
        return torch.randn(self.batch_size, self.time_series, self.feature_embed_dim)

    def test_forward(self):
        self.logger.info("Test Advanced Output Layer")
        model = self.generate_model()
        x = self.generate_input()
        output = model(x)
        self.logger.info(output.shape)
        self.assertEqual(output.shape, (self.batch_size, self.time_series, self.output_dim, self.output_sub_dim))
        self.logger.info("Test Finished")


class TestEstimationModel(LogTester):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.batch_size = 43
        self.time_series = 47
        self.input_channels = 53
        self.input_sub_channels = 59
        self.estimation_config = EstimationModel.EstimationModelConfig(
            decoder_config=Decoder.DecoderConfig(
                embed_dim=23,
                num_heads=5,
                d_ff=17,
                dropout=0.1,
                attn_dropout=0.1,
                modules_count=3,
                query_ratio=7,
                attn_embed_dim=26,
                ffn_qk_size=11,
                ffn_heads=2
            ),
            x_embeds=[
                AdvancedEmbeddingLayer.AdvancedEmbeddingLayerConfig(
                    feature_embed_dim=23,
                    channel_wised_embed_dim=29
                ),
                AdvancedEmbeddingLayer.AdvancedEmbeddingLayerConfig(
                    feature_embed_dim=23,
                    channel_wised_embed_dim=29
                ),
                AdvancedEmbeddingLayer.AdvancedEmbeddingLayerConfig(
                    feature_embed_dim=23,
                    channel_wised_embed_dim=29
                )
            ],
            num_decoders=5,
            num_combined=7,
            output_layers=[
                AdvancedOutputLayer.AdvancedOutputLayerConfig(
                    output_dim=31,
                    output_sub_dim=37,
                    channel_wised_dim=41
                ),
                AdvancedOutputLayer.AdvancedOutputLayerConfig(
                    output_dim=37,
                    output_sub_dim=31,
                    channel_wised_dim=41
                ),
                # AdvancedOutputLayer.AdvancedOutputLayerConfig(
                #     output_dim=41,
                #     output_sub_dim=31,
                #     channel_wised_dim=37
                # )
            ]
        )

    def generate_model(self):
        return EstimationModel(**self.estimation_config)

    def generate_input(self):
        list_to_return = []
        for _ in range(len(self.estimation_config["x_embeds"])):
            list_to_return.append(
                torch.randn(self.batch_size, self.time_series, self.input_channels, self.input_sub_channels))
        return list_to_return

    def test_forward(self):
        self.logger.info("Test Estimation Model")
        model = self.generate_model()
        x = self.generate_input()
        output = model(x)
        for i in range(len(self.estimation_config["output_layers"])):
            self.logger.info(output[i].shape)
            self.assertEqual(output[i].shape, (self.batch_size, self.time_series,
                                               self.estimation_config["output_layers"][i]["output_dim"],
                                               self.estimation_config["output_layers"][i]["output_sub_dim"]))
        self.logger.info("Test Finished")
