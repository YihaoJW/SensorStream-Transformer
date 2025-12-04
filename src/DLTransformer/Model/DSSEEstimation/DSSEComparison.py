from typing import List, Optional

import torch
from torch import nn, Tensor
from transformers import LlamaConfig, AutoModel

from ..FeatureEmbeddingLayers import AdvancedEmbeddingLayer, AdvancedOutputLayer
from ...Model import Decoder


class EstimationRNNModel(nn.Module):
    def __init__(self,
                 decoder_config: Decoder.DecoderConfig,
                 x_embeds: List[AdvancedEmbeddingLayer.AdvancedEmbeddingLayerConfig],
                 num_decoders: int,
                 output_layers: List[AdvancedOutputLayer.AdvancedOutputLayerConfig], **kwargs):
        super().__init__()
        embed_dim = decoder_config["embed_dim"]

        # calculate embed_dim * len(x_embeds) from x_embeds
        total_embed_dim = 0
        for input_layer in x_embeds:
            total_embed_dim += input_layer["feature_embed_dim"]
        self.embedding = nn.Linear(total_embed_dim, embed_dim)

        # Define the LSTM with the specified number of layers
        self.rnn = nn.LSTM(
            input_size=embed_dim,
            hidden_size=embed_dim,
            num_layers=num_decoders,
            dropout=decoder_config["dropout"],
            batch_first=True
        )

        self.input_layers = nn.ModuleList(
            [AdvancedEmbeddingLayer.from_config(**input_layer) for input_layer in x_embeds])

        self.output_layers = nn.ModuleList(
            [AdvancedOutputLayer.from_config(**output_layer) for output_layer in output_layers])

    def forward(self, x: List[Tensor], mask: Optional[List[Optional[Tensor]]] = None) -> List[Tensor]:
        x = [mod(x_i) for mod, x_i in zip(self.input_layers, x)]
        x = torch.cat(x, dim=-1)

        # Pass through the embedding layer to match the RNN input size
        x = self.embedding(x)

        # Pass through the LSTM
        x, _ = self.rnn(x)

        # Apply output layers to the final LSTM outputs
        return [output_layer(x) for output_layer in self.output_layers]


class EstimationTransformerModel(nn.Module):
    def __init__(self,
                 decoder_config: Decoder.DecoderConfig,
                 x_embeds: List[AdvancedEmbeddingLayer.AdvancedEmbeddingLayerConfig],
                 num_decoders: int,
                 output_layers: List[AdvancedOutputLayer.AdvancedOutputLayerConfig], **kwargs):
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
        total_embed_dim = 0
        for input_layer in x_embeds:
            total_embed_dim += input_layer["feature_embed_dim"]
        self.embedding = nn.Linear(total_embed_dim, attention_embed_dim * decoder_config["num_heads"])
        self.input_layers = nn.ModuleList(
            [AdvancedEmbeddingLayer.from_config(**input_layer) for input_layer in x_embeds])
        self.output_layers = nn.ModuleList(
            [AdvancedOutputLayer.from_config(**output_layer) for output_layer in output_layers])

    def forward(self, x: List[Tensor], mask: Optional[List[Optional[Tensor]]] = None) -> List[Tensor]:
        # Concat x and c
        x = [mod(x_i) for mod, x_i in zip(self.input_layers, x)]
        x = torch.cat(x, dim=-1)
        x = self.embedding(x)
        # Pass through the transformer model
        x = self.model(x, attention_mask=None)
        x = x.last_hidden_state
        return [output_layer(x) for output_layer in self.output_layers]
