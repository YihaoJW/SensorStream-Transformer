import logging
import sys
from unittest import TestCase

import torch

from DLTransformer.Model import Decoder, AdvancedEmbeddingLayer
from TSMixer.Model.TSMixer import TSMixerModel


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


class TestTSMixer(LogTester):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.batch_size = 43
        self.time_series = 47
        self.input_channels = 53
        self.input_sub_channels = 59
        self.max_length = 131
        self.time_projection = 512
        self.config = TSMixerModel.TSMixerModelConfig(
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
                ffn_heads=2,
                activation_type="swish_glu"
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
            num_combined=7,
            output_dim=2,
            num_decoders=5,
        )

    def generate_model(self):
        model = TSMixerModel(
            decoder_config=self.config["decoder_config"],
            x_embeds=self.config["x_embeds"],
            num_decoders=self.config["num_decoders"],
            num_combined=self.config["num_combined"],
            output_dim=self.config["output_dim"],
            time_projection=self.time_projection,
            max_length=self.max_length
        )
        return model

    def generate_input(self):
        # Generate test input data
        acc = torch.randn((self.batch_size, self.time_series, self.input_channels, self.input_sub_channels))
        ppg = torch.randn((self.batch_size, self.time_series, self.input_channels, self.input_sub_channels))
        temp = torch.randn((self.batch_size, self.time_series, self.input_channels, self.input_sub_channels))
        eda = torch.randn((self.batch_size, self.time_series, self.input_channels, self.input_sub_channels))
        return [acc, ppg, temp, eda]

    def generate_mask(self):
        mask_to_return = [torch.ones(self.batch_size, self.time_series).bool()] * len(self.config["x_embeds"])
        return mask_to_return

    def test_a_forward(self):
        self.logger.info("Test TSMixerModel without mask")
        model = self.generate_model()
        x = self.generate_input()
        output = model(x)
        self.logger.info(output.shape)
        self.assertEqual(output.shape, (self.batch_size, self.config["output_dim"]))
        self.logger.info("Test Finished")

    def test_b_forward_with_mask(self):
        self.logger.info("Test TSMixerModel with mask")
        model = self.generate_model()
        x = self.generate_input()
        mask = self.generate_mask()
        output = model(x, mask=mask)
        self.logger.info(output.shape)
        self.logger.info(output)
        self.assertEqual(output.shape, (self.batch_size, self.config["output_dim"]))
        self.logger.info("Test Finished")

    def test_c_gradient_flow(self):
        self.logger.info("Test TSMixerModel gradient flow")
        model = self.generate_model()
        x = self.generate_input()
        output = model(x)
        self.logger.info(output.shape)
        self.assertEqual(output.shape, (self.batch_size, self.config["output_dim"]))
        output_reference = torch.randn((self.batch_size, self.config["output_dim"]))
        bce = torch.nn.functional.binary_cross_entropy_with_logits(output, output_reference)
        bce.backward()
        for name, param in model.named_parameters():
            if param.grad is None:
                print(f"[DEBUG] Parameter {name} is unused (has no gradient)!")
        self.logger.info("Test Finished")

    def test_d_time_mixing(self):
        self.logger.info("Test TSMixerModel time mixing layer")
        model = self.generate_model()
        # Check that the model has TSMixer_layers
        self.assertTrue(hasattr(model, 'TSMixer_layers'))
        # Check that each layer has time_mix
        for i, layer in enumerate(model.TSMixer_layers):
            self.assertTrue(hasattr(layer, 'time_mix'))
            self.logger.info(f"Layer {i} has time_mix: {layer.time_mix}")
        self.logger.info("Test Finished")

    def test_e_feature_mixing(self):
        self.logger.info("Test TSMixerModel feature mixing layer")
        model = self.generate_model()
        # Check that the model has TSMixer_layers
        self.assertTrue(hasattr(model, 'TSMixer_layers'))
        # Check that each layer has feature_mix
        for i, layer in enumerate(model.TSMixer_layers):
            self.assertTrue(hasattr(layer, 'feature_mix'))
            self.logger.info(f"Layer {i} has feature_mix: {layer.feature_mix}")
        self.logger.info("Test Finished")

    def test_f_input_processing(self):
        self.logger.info("Test TSMixerModel input processing")
        model = self.generate_model()
        x = self.generate_input()
        processed_input = model.input_processing(x)
        self.logger.info(f"Processed input shape: {processed_input.shape}")
        # Check that the processed input has the expected shape
        self.assertEqual(processed_input.shape[0], self.batch_size)
        self.assertEqual(processed_input.shape[1], self.time_projection)
        self.logger.info("Test Finished")
