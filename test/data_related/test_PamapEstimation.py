import copy
import logging
import os
import sys
from pathlib import Path
from unittest import TestCase

import lightning as L
import torch

from DLTransformer.DataPipeline.PamapDataset import PamapDataFactory, PamapEnhancement
from DLTransformer.Model.AttentionModels import Decoder
from DLTransformer.Model.DSSEEstimation import DSSEEstimationModel
from DLTransformer.Model.DSSEEstimation.DSSEComparison import (
    EstimationRNNModel,
    EstimationTransformerModel,
)
from DLTransformer.Model.FeatureEmbeddingLayers import AdvancedEmbeddingLayer, AdvancedOutputLayer
from DLTransformer.training.PamapTraining.PamapTrainingWrap import PamapTrainingWrap
from DLTransformer.utils.config_mods import wipe_channel_wise_dim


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


class TestPamapEstimation(LogTester):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Data parameters
        self.load_path = Path(os.environ["PAMAP_DATA_DIR"])
        self.time_steps = 25
        self.lag = 60
        self.eval_min_lag = 80
        self.batch_size = 2
        self.train_test_ratio = 4

        # Model parameters
        self.num_classes = 18

        # Create model configuration
        self.config = DSSEEstimationModel.DSSEEstimationModelConfig(
            decoder_config=Decoder.DecoderConfig(
                embed_dim=256,
                num_heads=2,
                d_ff=512,
                dropout=0.1,
                attn_dropout=0.1,
                modules_count=5,
                query_ratio=2,
                attn_embed_dim=256,
                ffn_qk_size=128,
                activation_type="gelu",
                ffn_heads=2,
            ),
            x_embeds=[
                AdvancedEmbeddingLayer.AdvancedEmbeddingLayerConfig(
                    feature_embed_dim=256, channel_wised_embed_dim=2
                ),
                AdvancedEmbeddingLayer.AdvancedEmbeddingLayerConfig(
                    feature_embed_dim=256, channel_wised_embed_dim=2
                ),
                AdvancedEmbeddingLayer.AdvancedEmbeddingLayerConfig(
                    feature_embed_dim=256, channel_wised_embed_dim=4
                ),
                AdvancedEmbeddingLayer.AdvancedEmbeddingLayerConfig(
                    feature_embed_dim=256, channel_wised_embed_dim=4
                ),
                AdvancedEmbeddingLayer.AdvancedEmbeddingLayerConfig(
                    feature_embed_dim=256, channel_wised_embed_dim=4
                ),
            ],
            num_decoders=2,
            num_combined=2,
            output_layers=[
                AdvancedOutputLayer.AdvancedOutputLayerConfig(
                    output_dim=self.num_classes,
                    output_sub_dim=1,
                    channel_wised_dim=2,
                )
            ],
            deep_norm=True,
        )

        # Create data augmentation
        self.augment = PamapEnhancement(
            mask_enable_prob=0.6,
            additional_noise_enable_prob=0.8,
            abnormal_noise_enable_prob=0.25,
        )

    def setUp(self):
        self.logger.info("Setting up the PamapDataFactory")
        self.factory = PamapDataFactory(
            load_path=self.load_path,
            time_steps=self.time_steps,
            lag=self.lag,
            min_eval_lag=self.eval_min_lag,
            batch_size=self.batch_size,
            train_test_ratio=self.train_test_ratio
        )
        self.factory.prepare_data()
        self.factory.setup()

        # Apply data augmentation
        self.factory.update_transform(self.augment)

    def generate_model(self, config=None):
        """
        Generate a model based on the configuration
        """
        if config is None:
            config = self.config

        model = DSSEEstimationModel(
            decoder_config=config["decoder_config"],
            num_decoders=config["num_decoders"],
            x_embeds=config["x_embeds"],
            num_combined=config["num_combined"],
            output_layers=config["output_layers"]
        )
        return model

    def test_a_forward(self):
        """
        Test if the model can compute the data directly from the training dataset
        """
        self.logger.info("Testing forward pass with data from training dataset")

        # Create model
        model = self.generate_model()
        self.logger.info(f"Model created: {model.__class__.__name__}")

        # Get a batch from the training dataset
        train_dataloader = self.factory.train_dataloader()
        x, y = next(iter(train_dataloader))

        # Log input shapes
        self.logger.info("Input shapes:")
        for i, tensor in enumerate(x):
            self.logger.info(f"x[{i}] shape: {tensor.shape}")

        for i, tensor in enumerate(y):
            self.logger.info(f"y[{i}] shape: {tensor.shape}")

        # Forward pass
        with torch.no_grad():
            y_hat = model(x)

        # Log output shapes
        self.logger.info("Output shapes:")
        for i, tensor in enumerate(y_hat):
            self.logger.info(f"y_hat[{i}] shape: {tensor.shape}")

        # Check output shape
        self.assertEqual(len(y_hat), 1, "Model should output a single tensor")
        self.assertEqual(y_hat[0].shape[0], x[0].shape[0], "Batch size mismatch")
        self.assertEqual(y_hat[0].shape[1], x[0].shape[1], "Sequence length mismatch")
        self.assertEqual(y_hat[0].shape[2], self.num_classes, "Number of classes mismatch")
        self.assertEqual(y_hat[0].shape[3], 1, "Output sub-dimension mismatch")

        self.logger.info("Forward pass test passed")

    def test_b_training(self):
        """
        Test if the model can be trained for one epoch
        """
        self.logger.info("Testing training for one epoch")

        # Create model
        model = self.generate_model()

        # Feed dummy data to initialize weights
        train_dataloader = self.factory.train_dataloader()
        x, y = next(iter(train_dataloader))
        with torch.no_grad():
            model(x)
        self.logger.info("Model weights initialized with dummy data")
        # Create training wrapper
        training_wrap = PamapTrainingWrap(
            model=model,
            lr=1e-4,
            step_reduce=10,
            step_gamma=0.1,
            num_classes=self.num_classes
        )

        # Create trainer
        trainer = L.Trainer(
            accelerator='cpu',
            max_epochs=1,
            log_every_n_steps=1,
            enable_checkpointing=False,
            enable_progress_bar=True,
            logger=False  # Disable file logging, use stdout only
        )

        # Train for one epoch
        trainer.fit(
            model=training_wrap,
            datamodule=self.factory
        )

        self.logger.info("Training test passed")


class TestPamapEstimationCompersion(LogTester):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Data parameters
        self.load_path = Path(os.environ["PAMAP_DATA_DIR"])
        self.time_steps = 25
        self.lag = 60
        self.eval_min_lag = 80
        self.batch_size = 2
        self.train_test_ratio = 4

        # Model parameters
        self.num_classes = 18

        # Create model configuration
        self.config = DSSEEstimationModel.DSSEEstimationModelConfig(
            decoder_config=Decoder.DecoderConfig(
                embed_dim=256,
                num_heads=2,
                d_ff=512,
                dropout=0.1,
                attn_dropout=0.1,
                modules_count=5,
                query_ratio=2,
                attn_embed_dim=256,
                ffn_qk_size=128,
                activation_type="gelu",
                ffn_heads=2,
            ),
            x_embeds=[
                AdvancedEmbeddingLayer.AdvancedEmbeddingLayerConfig(
                    feature_embed_dim=256, channel_wised_embed_dim=2
                ),
                AdvancedEmbeddingLayer.AdvancedEmbeddingLayerConfig(
                    feature_embed_dim=256, channel_wised_embed_dim=2
                ),
                AdvancedEmbeddingLayer.AdvancedEmbeddingLayerConfig(
                    feature_embed_dim=256, channel_wised_embed_dim=4
                ),
                AdvancedEmbeddingLayer.AdvancedEmbeddingLayerConfig(
                    feature_embed_dim=256, channel_wised_embed_dim=4
                ),
                AdvancedEmbeddingLayer.AdvancedEmbeddingLayerConfig(
                    feature_embed_dim=256, channel_wised_embed_dim=4
                ),
            ],
            num_decoders=2,
            num_combined=2,
            output_layers=[
                AdvancedOutputLayer.AdvancedOutputLayerConfig(
                    output_dim=self.num_classes,
                    output_sub_dim=1,
                    channel_wised_dim=2,
                )
            ],
            deep_norm=True,
        )

        # Create data augmentation
        self.augment = PamapEnhancement(
            mask_enable_prob=0.6,
            additional_noise_enable_prob=0.8,
            abnormal_noise_enable_prob=0.25,
        )

    def setUp(self):
        self.logger.info("Setting up the PamapDataFactory for comparison tests")
        self.factory = PamapDataFactory(
            load_path=self.load_path,
            time_steps=self.time_steps,
            lag=self.lag,
            min_eval_lag=self.eval_min_lag,
            batch_size=self.batch_size,
            train_test_ratio=self.train_test_ratio
        )
        self.factory.prepare_data()
        self.factory.setup()
        # Apply data augmentation
        self.factory.update_transform(self.augment)

    def _assert_output_shapes(self, x, y_hat):
        # Log output shapes
        self.logger.info("Output shapes:")
        for i, tensor in enumerate(y_hat):
            self.logger.info(f"y_hat[{i}] shape: {tensor.shape}")
        # Check output shape
        self.assertEqual(len(y_hat), 1, "Model should output a single tensor")
        self.assertEqual(y_hat[0].shape[0], x[0].shape[0], "Batch size mismatch")
        self.assertEqual(y_hat[0].shape[1], x[0].shape[1], "Sequence length mismatch")
        self.assertEqual(y_hat[0].shape[2], self.num_classes, "Number of classes mismatch")
        self.assertEqual(y_hat[0].shape[3], 1, "Output sub-dimension mismatch")

    def test_a_forward_shie_lstm(self):
        """
        Test forward pass using SHIE-LSTM (EstimationRNNModel)
        """
        self.logger.info("Testing forward pass with SHIE-LSTM model")
        # Prepare config using the same converter as training script (SHIE-LSTM)
        cfg = copy.deepcopy(self.config)
        cfg = wipe_channel_wise_dim(cfg, wipe_input_layer=False, wipe_output_layer=False, lstm=True)
        model = EstimationRNNModel(
            **cfg
        )
        self.logger.info(f"Model created: {model.__class__.__name__}")
        # Get a batch
        train_dataloader = self.factory.train_dataloader()
        x, y = next(iter(train_dataloader))
        # Log input shapes
        self.logger.info("Input shapes:")
        for i, tensor in enumerate(x):
            self.logger.info(f"x[{i}] shape: {tensor.shape}")
        for i, tensor in enumerate(y):
            self.logger.info(f"y[{i}] shape: {tensor.shape}")
        # Forward pass
        with torch.no_grad():
            y_hat = model(x)
        # Assertions
        self._assert_output_shapes(x, y_hat)
        self.logger.info("SHIE-LSTM forward pass test passed")

    def test_b_forward_shie_transformer(self):
        """
        Test forward pass using SHIE-Transformer (EstimationTransformerModel)
        """
        self.logger.info("Testing forward pass with SHIE-Transformer model")
        # Prepare config using the same converter as training script (SHIE-Transformer)
        cfg = copy.deepcopy(self.config)
        cfg = wipe_channel_wise_dim(cfg, wipe_input_layer=False, wipe_output_layer=False, lstm=False)
        model = EstimationTransformerModel(
            **cfg,
        )
        self.logger.info(f"Model created: {model.__class__.__name__}")
        # Get a batch
        train_dataloader = self.factory.train_dataloader()
        x, y = next(iter(train_dataloader))
        # Log input shapes
        self.logger.info("Input shapes:")
        for i, tensor in enumerate(x):
            self.logger.info(f"x[{i}] shape: {tensor.shape}")
        for i, tensor in enumerate(y):
            self.logger.info(f"y[{i}] shape: {tensor.shape}")
        # Forward pass
        with torch.no_grad():
            y_hat = model(x)
        # Assertions
        self._assert_output_shapes(x, y_hat)
        self.logger.info("SHIE-Transformer forward pass test passed")

    def test_c_forward_lstm_only(self):
        """
        Test forward pass using plain LSTM-only settings (no channel-wise dims)
        """
        self.logger.info("Testing forward pass with LSTM-only model")
        # Prepare config using the same converter as training script (LSTM-only)
        cfg = copy.deepcopy(self.config)
        cfg = wipe_channel_wise_dim(cfg, wipe_input_layer=True, wipe_output_layer=True, lstm=True)
        model = EstimationRNNModel(
            **cfg,
        )
        self.logger.info(f"Model created: {model.__class__.__name__}")
        # Get a batch
        train_dataloader = self.factory.train_dataloader()
        x, y = next(iter(train_dataloader))
        # Log input shapes
        self.logger.info("Input shapes:")
        for i, tensor in enumerate(x):
            self.logger.info(f"x[{i}] shape: {tensor.shape}")
        for i, tensor in enumerate(y):
            self.logger.info(f"y[{i}] shape: {tensor.shape}")
        # Forward pass
        with torch.no_grad():
            y_hat = model(x)
        # Assertions
        self._assert_output_shapes(x, y_hat)
        self.logger.info("LSTM-only forward pass test passed")


if __name__ == "__main__":
    import unittest

    unittest.main()
