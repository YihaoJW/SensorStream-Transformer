from typing import List, Optional

import torch
from torch import nn, Tensor
from transformers import LlamaConfig, AutoModel

from DLTransformer.Model import Decoder
from DLTransformer.Model.FeatureEmbeddingLayers import AdvancedEmbeddingLayer, AdvancedOutputLayer
from DLTransformer.training.DSSETraining.DSSETrainingWrap import DSSETrainingWrap
from DLTransformer.training.PamapTraining.PamapTrainingWrap import PamapTrainingWrap
from DLTransformer.training.RoomOccupationTraining.RoomOccupationTrainingWrap import \
    TrainingWrap as RoomOccupationTrainingWrap


class ITransformer(nn.Module):
    def __init__(self,
                 decoder_config: Decoder.DecoderConfig,
                 x_embeds: List[AdvancedEmbeddingLayer.AdvancedEmbeddingLayerConfig],
                 num_decoders: int,
                 output_layers: List[AdvancedOutputLayer.AdvancedOutputLayerConfig],
                 input_time_steps=24,
                 output_time_steps=1,
                 **kwargs):
        super().__init__()
        # Define the model configuration with desired parameters
        self.config = LlamaConfig(
            vocab_size=1,
            hidden_size=decoder_config["attn_embed_dim"] * decoder_config["num_heads"],
            intermediate_size=decoder_config["d_ff"],
            num_attention_heads=decoder_config["num_heads"],
            num_hidden_layers=num_decoders,
            hidden_act="gelu",
            max_position_embeddings=512,
            rope_scaling={"rope_type": "linear", "factor": 1.0},
            qkv_bias=True,
            attention_probs_dropout_prob=decoder_config["attn_dropout"],
            hidden_dropout_prob=decoder_config["dropout"],
            use_cache=False,
            num_key_value_heads=decoder_config["num_heads"],
        )

        # Initialize the backbone model with the configuration
        self.model = AutoModel.from_config(self.config)
        # remove embedding layer
        self.model.embed_tokens = nn.Identity()
        embed_dim = decoder_config["embed_dim"]
        attention_embed_dim = decoder_config["attn_embed_dim"]
        self.time_steps = input_time_steps
        self.output_time_steps = output_time_steps
        self.embedding = nn.Linear(self.time_steps, attention_embed_dim * decoder_config["num_heads"])
        self.output_embedding = nn.Linear(attention_embed_dim * decoder_config["num_heads"], self.output_time_steps)
        self.input_layers = nn.ModuleList(
            [AdvancedEmbeddingLayer.from_config(**input_layer) for input_layer in x_embeds])
        self.output_layers = nn.ModuleList(
            [AdvancedOutputLayer.from_config(**output_layer) for output_layer in output_layers])

    def forward(self, x: List[Tensor], mask: Optional[List[Optional[Tensor]]] = None) -> List[Tensor]:
        # Concat x and c
        x = [mod(x_i) for mod, x_i in zip(self.input_layers, x)]
        x = torch.cat(x, dim=-1)
        # itransformer B,T,C -> B,C,T
        x = x.permute(0, 2, 1)
        x = self.embedding(x)
        # Pass through the transformer model
        x = self.model(x, attention_mask=None)
        x = x.last_hidden_state  # B,C,T
        x = self.output_embedding(x)  # B,C,T
        x = x.permute(0, 2, 1)  # B,T,C, T=output_time_steps default 1
        return [output_layer(x) for output_layer in self.output_layers]


class ITransDSSEWarp(DSSETrainingWrap):

    def _shared_step(self, batch, batch_idx, stage='train'):
        x, y = batch
        y_hat: List[torch.Tensor] = self.model(x=x, mask=None)
        y_hat_out = y_hat[0]  # B,T,C, T = 1
        y_out = y[0][:, -self.model.output_time_steps:].contiguous()
        loss = self.criterion(y_hat_out, y_out)

        with torch.no_grad():
            if stage == 'train':
                self.train_metrics(y_hat_out, y_out)
                self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True)
                self.log_dict(self.train_metrics, prog_bar=True, on_step=True, on_epoch=True)
            if stage == 'valid':
                self.valid_metrics(y_hat_out, y_out)
                self.log("valid_loss", loss, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)
                self.log_dict(self.valid_metrics, prog_bar=True, on_step=False, on_epoch=True)
        return loss


class ITransRoomOccupationWarp(RoomOccupationTrainingWrap):

    def _shared_step(self, batch, batch_idx, stage='train'):
        x, y = batch
        y_hat: List[torch.Tensor] = self.model(x=x, mask=None)
        # cut y_out to match y_hat
        y_out_list = [y_i[:, -self.model.output_time_steps:].contiguous() for y_i in y]
        loss = self.combined_loss(y_hat, y_out_list)

        with torch.no_grad():
            y_hat_metrics, y_true_metrics = self.y_shape_adjust(y_hat[0], y_out_list[0])
            if stage == 'train':
                self.train_metrics(y_hat_metrics, y_true_metrics)
                self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True)
                self.log_dict(self.train_metrics, prog_bar=True, on_step=True, on_epoch=True)
            if stage == 'valid':
                self.valid_metrics(y_hat_metrics, y_true_metrics)
                self.log("valid_loss", loss, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)
                self.log_dict(self.valid_metrics, prog_bar=True, on_step=False, on_epoch=True)
        return loss


class ITransPamapWarp(PamapTrainingWrap):

    def _shared_step(self, batch, batch_idx, stage='train'):
        x, y = batch
        # Model output will be a list of tensors, where y_hat[0] contains the predictions
        y_hat: List[torch.Tensor] = self.model(x=x, mask=None)
        # Update time step to one
        y = [y_i[:, -self.model.output_time_steps:].contiguous() for y_i in y]
        y_true = y[0].squeeze(-1).squeeze(-1).long()  # Convert to [batch_size, lag]
        y_pred_raw = y_hat[0].squeeze(-1)  # Convert to [batch_size, lag, num_classes]
        y_pred_transposed = y_pred_raw.transpose(1, 2)  # [batch_size, num_classes, lag]
        # No need to reshape - CrossEntropyLoss can handle multi-dimensional inputs
        loss = self.criterion(y_pred_transposed, y_true)
        # For metrics evaluation, only use the last time step (same as DSSETrainingWrap)
        # Extract only the last time step for evaluation
        y_pred_eval = y_pred_transposed[:, :, -1:].contiguous()  # [batch_size, num_classes, 1]
        y_true_eval = y_true[:, -1:].contiguous()  # [batch_size, 1]

        with torch.no_grad():
            if stage == 'train':
                self.train_metrics(y_pred_eval, y_true_eval)
                self.train_metrics_full(y_pred_transposed, y_true)
                self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True)
                self.log_dict(self.train_metrics, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True)
            if stage == 'valid':
                self.valid_metrics_full(y_pred_transposed, y_true)
                self.valid_metrics(y_pred_eval, y_true_eval)
                self.log("valid_loss", loss, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)
                self.log_dict(self.valid_metrics, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)
        return loss
