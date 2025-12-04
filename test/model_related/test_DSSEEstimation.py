import copy
import logging
import sys
from unittest import TestCase

import torch

from DLTransformer.Model.AttentionModels import Decoder
from DLTransformer.Model.DSSEEstimation import DSSEEstimationModel, DSSEEstimationI2E, DSSEEstimationImputation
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
        # set default logging level to INFO
        logging.getLogger().setLevel(logging.DEBUG)


class TestDSSEEstimation(LogTester):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.batch_size = 43
        self.time_series = 24
        self.input_channels = 53
        self.input_sub_channels = 59
        self.config = DSSEEstimationModel.DSSEEstimationModelConfig(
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
            )], deep_norm=True
        )

    def generate_model(self, config=None):
        if config is None:
            return DSSEEstimationModel(**self.config)
        return DSSEEstimationModel(**config)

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
        self.logger.info("Test DSSEEstimationModel without mask")
        model = self.generate_model()
        x = self.generate_input()
        output = model(x)[0]
        self.logger.info(output.shape)
        self.assertEqual(output.shape, (self.batch_size, self.time_series,
                                        self.config["output_layers"][0]["output_dim"],
                                        self.config["output_layers"][0]["output_sub_dim"]))
        self.logger.info("Test Finished")

    def test_b_forward(self):
        self.logger.info("Test DSSEEstimationModel with mask")
        model = self.generate_model()
        x = self.generate_input()
        mask = self.generate_mask()
        output = model(x, mask=mask)[0]
        self.logger.info(output.shape)
        # self.logger.info(output)
        self.assertEqual(output.shape, (self.batch_size, self.time_series,
                                        self.config["output_layers"][0]["output_dim"],
                                        self.config["output_layers"][0]["output_sub_dim"]))
        self.logger.info("Test Finished")

    def test_c_forward(self):
        self.logger.info("Test DSSEEstimationModel without mask")
        model = self.generate_model()
        x = self.generate_input()
        output = model(x)[0]
        self.logger.info(output.shape)
        self.assertEqual(output.shape, (self.batch_size, self.time_series,
                                        self.config["output_layers"][0]["output_dim"],
                                        self.config["output_layers"][0]["output_sub_dim"]))
        output_reference = torch.randn((self.batch_size, self.time_series,
                                        self.config["output_layers"][0]["output_dim"],
                                        self.config["output_layers"][0]["output_sub_dim"]))
        mse = torch.nn.functional.mse_loss(output, output_reference)
        mse.backward()
        for name, param in model.named_parameters():
            if param.grad is None:
                print(f"[DEBUG] Parameter {name} is unused (has no gradient)!")
        self.logger.info("Test Finished")

    def test_d_forward(self):
        self.logger.info("Test DSSEEstimationModel with zero channel_wise_embed_dim")
        config = copy.deepcopy(self.config)
        for x in config["x_embeds"]:
            x["channel_wised_embed_dim"] = 0
        config["output_layers"][0]["channel_wised_dim"] = 0
        model = self.generate_model(config)
        x = self.generate_input()
        output = model(x)[0]
        self.logger.info(output.shape)
        self.assertEqual(output.shape, (self.batch_size, self.time_series,
                                        self.config["output_layers"][0]["output_dim"],
                                        self.config["output_layers"][0]["output_sub_dim"]))
        output_reference = torch.randn((self.batch_size, self.time_series,
                                        self.config["output_layers"][0]["output_dim"],
                                        self.config["output_layers"][0]["output_sub_dim"]))
        mse = torch.nn.functional.mse_loss(output, output_reference)
        mse.backward()
        for name, param in model.named_parameters():
            if param.grad is None:
                print(f"[DEBUG] Parameter {name} is unused (has no gradient)!")
        self.logger.info("Test Finished")


class TestDSSEImputationEstimation(LogTester):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.batch_size = 43
        self.time_series = 24
        self.input_channels = [53, 61]
        self.input_sub_channels = [59, 67]
        self.config = DSSEEstimationModel.DSSEEstimationModelConfig(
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
                output_dim=53,
                output_sub_dim=59,
                channel_wised_dim=73
            ),
                AdvancedOutputLayer.AdvancedOutputLayerConfig(
                    output_dim=61,
                    output_sub_dim=67,
                    channel_wised_dim=73
                ),
            ]
        )

    def generate_model(self, config=None):
        if config is None:
            return DSSEEstimationImputation(**self.config)
        return DSSEEstimationImputation(**config)

    def generate_input(self):
        inputs_to_return = []
        for i in range(len(self.config["x_embeds"])):
            inputs_to_return.append(
                torch.randn(self.batch_size, self.time_series, self.input_channels[i], self.input_sub_channels[i]))
        return inputs_to_return

    def generate_mask(self):
        mask_to_return = [torch.ones(self.batch_size, self.time_series).bool()] * len(self.config["x_embeds"])
        return mask_to_return

    def test_a_forward(self):
        self.logger.info("Test DSSEEstimationModel without mask")
        model = self.generate_model()
        x = self.generate_input()
        output = model(x)

        for i in range(len(self.config["output_layers"])):
            self.logger.info(output[i].shape)
            self.assertEqual(output[i].shape, (self.batch_size, self.time_series,
                                               self.config["output_layers"][i]["output_dim"],
                                               self.config["output_layers"][i]["output_sub_dim"]))
            self.assertEqual(output[i].shape,
                             (self.batch_size, self.time_series, self.input_channels[i], self.input_sub_channels[i]))
        self.logger.info("Test Finished")

    def test_b_forward(self):
        self.logger.info("Test DSSEEstimationModel with mask")
        model = self.generate_model()
        x = self.generate_input()
        mask = self.generate_mask()
        output = model(x, mask=mask)

        for i in range(len(self.config["output_layers"])):
            self.logger.info(output[i].shape)
            self.assertEqual(output[i].shape, (self.batch_size, self.time_series,
                                               self.config["output_layers"][i]["output_dim"],
                                               self.config["output_layers"][i]["output_sub_dim"]))
            self.assertEqual(output[i].shape,
                             (self.batch_size, self.time_series, self.input_channels[i], self.input_sub_channels[i]))
        self.logger.info("Test Finished")

    def test_c_forward(self):
        self.logger.info("Test DSSEEstimationModel without mask")
        model = self.generate_model()
        x = self.generate_input()
        output = model(x)
        for i in range(len(self.config["output_layers"])):
            self.logger.info(output[i].shape)
            self.assertEqual(output[i].shape, (self.batch_size, self.time_series,
                                               self.config["output_layers"][i]["output_dim"],
                                               self.config["output_layers"][i]["output_sub_dim"]))
            self.assertEqual(output[i].shape,
                             (self.batch_size, self.time_series, self.input_channels[i], self.input_sub_channels[i]))
        output_reference = [torch.randn((self.batch_size, self.time_series,
                                         self.config["output_layers"][i]["output_dim"],
                                         self.config["output_layers"][i]["output_sub_dim"])) for i in
                            range(len(self.config["output_layers"]))]

        mse = [torch.nn.functional.mse_loss(output[i], output_reference[i]) for i in
               range(len(self.config["output_layers"]))]
        mse_total = torch.stack(mse).mean()
        mse_total.backward()
        for name, param in model.named_parameters():
            if param.grad is None:
                print(f"[DEBUG] Parameter {name} is unused (has no gradient)!")
        self.logger.info("Test Finished")

    def test_d_forward(self):
        self.logger.info("Test DSSEEstimationModel with zero channel_wise_embed_dim")
        config = copy.deepcopy(self.config)
        for x in config["x_embeds"]:
            x["channel_wised_embed_dim"] = 0
        config["output_layers"][0]["channel_wised_dim"] = 0
        model = self.generate_model(config)
        x = self.generate_input()
        output = model(x)
        for i in range(len(self.config["output_layers"])):
            self.logger.info(output[i].shape)
            self.assertEqual(output[i].shape, (self.batch_size, self.time_series,
                                               self.config["output_layers"][i]["output_dim"],
                                               self.config["output_layers"][i]["output_sub_dim"]))
            self.assertEqual(output[i].shape,
                             (self.batch_size, self.time_series, self.input_channels[i], self.input_sub_channels[i]))
        output_reference = [torch.randn((self.batch_size, self.time_series,
                                         self.config["output_layers"][i]["output_dim"],
                                         self.config["output_layers"][i]["output_sub_dim"])) for i in
                            range(len(self.config["output_layers"]))]

        mse = [torch.nn.functional.mse_loss(output[i], output_reference[i]) for i in
               range(len(self.config["output_layers"]))]
        mse_total = torch.stack(mse).mean()
        mse_total.backward()
        for name, param in model.named_parameters():
            if param.grad is None:
                print(f"[DEBUG] Parameter {name} is unused (has no gradient)!")
        self.logger.info("Test Finished")


class TestDSSEI2EEstimation(LogTester):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.batch_size = 43
        self.time_series = 24
        self.input_channels = [53, 61, 61]
        self.input_sub_channels = [59, 67, 67]
        self.config = DSSEEstimationModel.DSSEEstimationModelConfig(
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
                output_dim=53,
                output_sub_dim=59,
                channel_wised_dim=73
            ),
                AdvancedOutputLayer.AdvancedOutputLayerConfig(
                    output_dim=61,
                    output_sub_dim=67,
                    channel_wised_dim=73
                ),
                AdvancedOutputLayer.AdvancedOutputLayerConfig(
                    output_dim=61,
                    output_sub_dim=67,
                    channel_wised_dim=73
                ),
            ]
        )

    def generate_model(self, config=None):
        if config is None:
            return DSSEEstimationI2E(**self.config)
        return DSSEEstimationI2E(**config)

    def generate_input(self):
        inputs_to_return = []
        for i in range(len(self.config["x_embeds"])):
            inputs_to_return.append(
                torch.randn(self.batch_size, self.time_series, self.input_channels[i], self.input_sub_channels[i]))
        return inputs_to_return

    def generate_mask(self):
        mask_to_return = [torch.ones(self.batch_size, self.time_series).bool()] * len(self.config["x_embeds"])
        return mask_to_return

    def test_a_forward(self):
        self.logger.info("Test DSSEI2E without mask")
        model = self.generate_model()
        x = self.generate_input()
        output = model(x)

        for i in range(len(self.config["output_layers"])):
            self.logger.info(output[i].shape)
            self.assertEqual(output[i].shape, (self.batch_size, self.time_series,
                                               self.config["output_layers"][i]["output_dim"],
                                               self.config["output_layers"][i]["output_sub_dim"]))
            self.assertEqual(output[i].shape,
                             (self.batch_size, self.time_series, self.input_channels[i], self.input_sub_channels[i]))
        self.logger.info("Test Finished")

    def test_b_forward(self):
        self.logger.info("Test DSSEEstimationModel with mask")
        model = self.generate_model()
        x = self.generate_input()
        mask = self.generate_mask()
        output = model(x, mask=mask)

        for i in range(len(self.config["output_layers"])):
            self.logger.info(output[i].shape)
            self.assertEqual(output[i].shape, (self.batch_size, self.time_series,
                                               self.config["output_layers"][i]["output_dim"],
                                               self.config["output_layers"][i]["output_sub_dim"]))
            self.assertEqual(output[i].shape,
                             (self.batch_size, self.time_series, self.input_channels[i], self.input_sub_channels[i]))
        self.logger.info("Test Finished")

    def test_c_forward(self):
        self.logger.info("Test DSSEEstimationModel without mask")
        model = self.generate_model()
        x = self.generate_input()
        output = model(x)
        for i in range(len(self.config["output_layers"])):
            self.logger.info(output[i].shape)
            self.assertEqual(output[i].shape, (self.batch_size, self.time_series,
                                               self.config["output_layers"][i]["output_dim"],
                                               self.config["output_layers"][i]["output_sub_dim"]))
            self.assertEqual(output[i].shape,
                             (self.batch_size, self.time_series, self.input_channels[i], self.input_sub_channels[i]))
        output_reference = [torch.randn((self.batch_size, self.time_series,
                                         self.config["output_layers"][i]["output_dim"],
                                         self.config["output_layers"][i]["output_sub_dim"])) for i in
                            range(len(self.config["output_layers"]))]

        mse = [torch.nn.functional.mse_loss(output[i], output_reference[i]) for i in
               range(len(self.config["output_layers"]))]
        mse_total = torch.stack(mse).mean()
        mse_total.backward()
        for name, param in model.named_parameters():
            if param.grad is None:
                print(f"[DEBUG] Parameter {name} is unused (has no gradient)!")
        self.logger.info("Test Finished")

    def test_d_forward(self):
        self.logger.info("Test DSSEEstimationModel with zero channel_wise_embed_dim")
        config = copy.deepcopy(self.config)
        for x in config["x_embeds"]:
            x["channel_wised_embed_dim"] = 0
        config["output_layers"][0]["channel_wised_dim"] = 0
        model = self.generate_model(config)
        x = self.generate_input()
        output = model(x)
        for i in range(len(self.config["output_layers"])):
            self.logger.info(output[i].shape)
            self.assertEqual(output[i].shape, (self.batch_size, self.time_series,
                                               self.config["output_layers"][i]["output_dim"],
                                               self.config["output_layers"][i]["output_sub_dim"]))
            self.assertEqual(output[i].shape,
                             (self.batch_size, self.time_series, self.input_channels[i], self.input_sub_channels[i]))
        output_reference = [torch.randn((self.batch_size, self.time_series,
                                         self.config["output_layers"][i]["output_dim"],
                                         self.config["output_layers"][i]["output_sub_dim"])) for i in
                            range(len(self.config["output_layers"]))]

        mse = [torch.nn.functional.mse_loss(output[i], output_reference[i]) for i in
               range(len(self.config["output_layers"]))]
        mse_total = torch.stack(mse).mean()
        mse_total.backward()
        for name, param in model.named_parameters():
            if param.grad is None:
                print(f"[DEBUG] Parameter {name} is unused (has no gradient)!")
        self.logger.info("Test Finished")
