import logging
import sys
from unittest import TestCase

import torch

# Add the src directory to the Python path
from DLTransformer.Model.FeatureEmbeddingLayers import AdvancedEmbeddingLayer
from MBT.Model.MBT import MBTModel, MBTDecoder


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


class TestMBTModel(LogTester):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.batch_size = 43
        self.time_series = 47
        self.input_channels = 53
        self.input_sub_channels = 59
        self.config = {
            "decoder_config": MBTDecoder.DecoderConfig(
                embed_dim=23,
                num_heads=5,
                d_ff=17,
                dropout=0.1,
                attn_dropout=0.1,
                modules_count=4,
                query_ratio=7,
                attn_embed_dim=26,
                ffn_qk_size=11,
                ffn_heads=2,
                time_sequence_method="transformer",
                activation_type="swish_glu"
            ),
            "x_embeds": [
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
            "num_decoders": 5,
            "num_combined": 7,
            "output_dim": 2,
            "bottle_neck_count": 13
        }

    def generate_model(self, deep_norm=False):
        config = self.config.copy()
        config["deep_norm"] = deep_norm
        return MBTModel(**config)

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
        self.logger.info("Test MBTModel with mask")
        model = self.generate_model()
        x = self.generate_input()
        mask = self.generate_mask()
        output = model(x, mask=mask)[0]
        self.logger.info(output.shape)
        self.assertEqual(output.shape, (self.batch_size, self.config["output_dim"]))
        self.logger.info("Test Finished")

    def test_b_forward_deep_norm(self):
        self.logger.info("Test MBTModel with deep_norm=True")
        model = self.generate_model(deep_norm=True)
        x = self.generate_input()
        mask = self.generate_mask()
        output = model(x, mask=mask)[0]
        self.logger.info(output.shape)
        self.assertEqual(output.shape, (self.batch_size, self.config["output_dim"]))
        self.logger.info("Test Finished")

    def test_c_backward(self):
        self.logger.info("Test MBTModel backward pass")
        model = self.generate_model()
        x = self.generate_input()
        mask = self.generate_mask()
        output = model(x, mask=mask)[0]
        self.logger.info(output.shape)
        self.assertEqual(output.shape, (self.batch_size, self.config["output_dim"]))

        # Test backward pass
        output_reference = torch.randn((self.batch_size, self.config["output_dim"]))
        bce = torch.nn.functional.binary_cross_entropy_with_logits(output, output_reference)
        bce.backward()

        # Check for unused parameters
        for name, param in model.named_parameters():
            if param.grad is None:
                print(f"[DEBUG] Parameter {name} is unused (has no gradient)!")

        self.logger.info("Test Finished")
