import copy
import logging
import sys
from unittest import TestCase

import torch

from DLTransformer.Model.AttentionModels import Decoder
from DLTransformer.Model.DSSEEstimation import DSSEComparison, DSSEEstimation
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


class TestDSSEComparison(LogTester):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.batch_size = 43
        self.time_series = 24
        self.input_channels = 53
        self.input_sub_channels = 59
        self.config = DSSEEstimation.DSSEEstimationModel.DSSEEstimationModelConfig(
            decoder_config=Decoder.DecoderConfig(
                embed_dim=23,
                num_heads=5,
                d_ff=17,
                dropout=0.1,
                attn_dropout=0.1,
                modules_count=2,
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
                )
            ],
            num_decoders=3,
            num_combined=7,
            output_layers=[AdvancedOutputLayer.AdvancedOutputLayerConfig(
                output_dim=61,
                output_sub_dim=67,
                channel_wised_dim=73
            )]
        )

    def generate_rnn_model(self, config=None):
        if config is None:
            return DSSEComparison.EstimationRNNModel(**self.config)
        return DSSEComparison.EstimationRNNModel(**config)

    def generate_transformer_model(self, config=None):
        if config is None:
            return DSSEComparison.EstimationTransformerModel(**self.config)
        return DSSEComparison.EstimationTransformerModel(**config)

    def generate_input(self):
        inputs_to_return = []
        for i in range(len(self.config["x_embeds"])):
            inputs_to_return.append(
                torch.randn(self.batch_size, self.time_series, self.input_channels, self.input_sub_channels))
        return inputs_to_return

    def generate_mask(self):
        mask_to_return = [torch.ones(self.batch_size, self.time_series).bool()] * len(self.config["x_embeds"])
        return mask_to_return

    def test_a_forward(self):
        self.logger.info("Test DSSE RNN comparison model")
        model = self.generate_rnn_model()
        x = self.generate_input()
        output = model(x)[0]
        self.logger.info(output.shape)
        self.assertEqual(output.shape, (self.batch_size, self.time_series,
                                        self.config["output_layers"][0]["output_dim"],
                                        self.config["output_layers"][0]["output_sub_dim"]))
        self.logger.info("Test Finished")

    def test_b_forward(self):
        self.logger.info("Test DSSE Transformer comparison with input channel_wise_dim non zero")
        config = copy.deepcopy(self.config)
        config["output_layers"][0]["channel_wised_dim"] = 0
        model = self.generate_transformer_model(config)
        x = self.generate_input()
        output = model(x)[0]
        self.logger.info(output.shape)
        self.assertEqual(output.shape, (self.batch_size, self.time_series,
                                        self.config["output_layers"][0]["output_dim"],
                                        self.config["output_layers"][0]["output_sub_dim"]))
        self.logger.info("Test Finished")

    def test_c_forward(self):
        self.logger.info("Test DSSE Transformer comparison with input channel_wise_dim zero")
        config = copy.deepcopy(self.config)
        for x in config["x_embeds"]:
            x["channel_wised_embed_dim"] = 0
        config["output_layers"][0]["channel_wised_dim"] = 0
        model = self.generate_transformer_model(config)
        x = self.generate_input()
        output = model(x)[0]
        self.logger.info(output.shape)
        self.assertEqual(output.shape, (self.batch_size, self.time_series,
                                        self.config["output_layers"][0]["output_dim"],
                                        self.config["output_layers"][0]["output_sub_dim"]))
        self.logger.info("Test Finished")
