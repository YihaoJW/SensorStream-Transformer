import logging
import sys
from unittest import TestCase

import torch

from CroSSL.Model.CroSSL import CroSSLModel
from DLTransformer.Model import Decoder, AdvancedEmbeddingLayer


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


class TestCogLoadCroSSL(LogTester):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.batch_size = 43
        self.time_series = 47
        self.input_channels = 53
        self.input_sub_channels = 59
        self.max_length = 100
        self.mask_rate = 0.15
        self.config = CroSSLModel.CroSSLModelConfig(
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
            output_dim=2
        )

    def generate_model(self):
        return CroSSLModel(
            decoder_config=self.config["decoder_config"],
            x_embeds=self.config["x_embeds"],
            num_combined=self.config["num_combined"],
            output_dim=self.config["output_dim"],
            mask_rate=self.mask_rate,
            max_length=self.max_length
        )

    def generate_input(self):
        # Following the pattern in CroSSLTrainingScript.py's create_dummy_data function
        # but with our test dimensions
        acc = torch.randn((self.batch_size, self.time_series, self.input_channels, self.input_sub_channels))
        ppg = torch.randn((self.batch_size, self.time_series, self.input_channels, self.input_sub_channels))
        temp = torch.randn((self.batch_size, self.time_series, self.input_channels, self.input_sub_channels))
        eda = torch.randn((self.batch_size, self.time_series, self.input_channels, self.input_sub_channels))
        return [acc, ppg, temp, eda]

    def generate_mask(self):
        mask_to_return = [torch.ones(self.batch_size, self.time_series).bool()] * len(self.config["x_embeds"])
        return mask_to_return

    def test_a_forward(self):
        self.logger.info("Test CroSSLModel without mask")
        model = self.generate_model()
        x = self.generate_input()
        output = model(x)
        self.logger.info(output.shape)
        self.assertEqual(output.shape, (self.batch_size, self.config["output_dim"]))
        self.logger.info("Test Finished")

    def test_c_forward(self):
        self.logger.info("Test CroSSLModel without mask and check gradients")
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

    def test_d_embedding(self):
        self.logger.info("Test CroSSLModel embedding generation")
        model = self.generate_model()
        x = self.generate_input()
        embedding = model.get_emb(x)
        self.logger.info(embedding.shape)
        self.assertEqual(embedding.shape, (self.batch_size, self.config["decoder_config"]["embed_dim"]))
        self.logger.info("Test Finished")

    def test_e_masked_pair_embedding(self):
        self.logger.info("Test CroSSLModel masked pair embedding")
        model = self.generate_model()
        x = self.generate_input()
        emb1, emb2 = model.masked_pair_embedding(x)
        self.logger.info(f"Embedding 1 shape: {emb1.shape}")
        self.logger.info(f"Embedding 2 shape: {emb2.shape}")
        self.assertEqual(emb1.shape, (self.batch_size, self.config["decoder_config"]["embed_dim"]))
        self.assertEqual(emb2.shape, (self.batch_size, self.config["decoder_config"]["embed_dim"]))
        # Check that the embeddings are different due to different masking
        self.assertFalse(torch.allclose(emb1, emb2))
        self.logger.info("Test Finished")

    def test_f_prediction_from_embedding(self):
        self.logger.info("Test CroSSLModel prediction from embedding")
        model = self.generate_model()
        x = self.generate_input()
        embedding = model.get_emb(x)
        prediction = model.prediction_from_embedding(embedding)
        self.logger.info(prediction.shape)
        self.assertEqual(prediction.shape, (self.batch_size, self.config["output_dim"]))
        self.logger.info("Test Finished")
