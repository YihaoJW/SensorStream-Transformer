import logging
import sys
from unittest import TestCase

import torch

from DLTransformer.Model.AttentionModels import Decoder
from DLTransformer.Model.CogLoadEstimation.CogLoadEstimation import CogLoadEstimationModel
from DLTransformer.Model.FeatureEmbeddingLayers import AdvancedEmbeddingLayer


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


class TestCogLoadEstimation(LogTester):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.batch_size = 43
        self.time_series = 47
        self.input_channels = 53
        self.input_sub_channels = 59
        self.config = CogLoadEstimationModel.CogLoadEstimationModelConfig(
            decoder_config=Decoder.DecoderConfig(
                embed_dim=23,
                num_heads=5,
                d_ff=17,
                dropout=0.1,
                attn_dropout=0.1,
                modules_count=4,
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
                ),
                AdvancedEmbeddingLayer.AdvancedEmbeddingLayerConfig(
                    feature_embed_dim=23,
                    channel_wised_embed_dim=29
                )
            ],
            num_decoders=5,
            num_combined=7,
            output_dim=2
        )

    def generate_model(self, act_type=False):
        if act_type is True:
            self.config["decoder_config"]["activation_type"] = "gelu"
        else:
            self.config["decoder_config"]["activation_type"] = "swish_glu"
        return CogLoadEstimationModel(**self.config)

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
        self.logger.info("Test CogLoadEstimationModel without mask")
        model = self.generate_model()
        x = self.generate_input()
        output = model(x)[0]
        self.logger.info(output.shape)
        self.assertEqual(output.shape, (self.batch_size, self.config["output_dim"]))
        self.logger.info("Test Finished")

    def test_b_forward(self):
        self.logger.info("Test CogLoadEstimationModel with mask")
        model = self.generate_model()
        x = self.generate_input()
        mask = self.generate_mask()
        output = model(x, mask=mask)[0]
        self.logger.info(output.shape)
        self.logger.info(output)
        self.assertEqual(output.shape, (self.batch_size, self.config["output_dim"]))
        self.logger.info("Test Finished")

    def test_c_forward(self):
        self.logger.info("Test CogLoadEstimationModel without mask")
        model = self.generate_model()
        x = self.generate_input()
        output = model(x)[0]
        self.logger.info(output.shape)
        self.assertEqual(output.shape, (self.batch_size, self.config["output_dim"]))
        output_reference = torch.randn((self.batch_size, self.config["output_dim"]))
        bce = torch.nn.functional.binary_cross_entropy_with_logits(output, output_reference)
        bce.backward()
        for name, param in model.named_parameters():
            if param.grad is None:
                print(f"[DEBUG] Parameter {name} is unused (has no gradient)!")
        self.logger.info("Test Finished")

    def test_e_forward(self):
        self.logger.info("Test CogLoadEstimationModel with GELU activation")
        model = self.generate_model(act_type=True)
        x = self.generate_input()
        mask = self.generate_mask()
        output = model(x, mask=mask)[0]
        self.logger.info(output.shape)
        self.logger.info(output)
        self.assertEqual(output.shape, (self.batch_size, self.config["output_dim"]))
        self.logger.info("Test Finished")
