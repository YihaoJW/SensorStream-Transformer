from typing import List, Optional

import torch
from torch import nn, Tensor
from transformers import LlamaConfig, AutoModel

from ..AttentionModels import AttentionPoolingLayer
from ..FeatureEmbeddingLayers import AdvancedEmbeddingLayer
from ..ResiFFN import ResidualFFN
from ...Model import Decoder


class EstimationRNNModel(nn.Module):
    def __init__(self,
                 decoder_config: Decoder.DecoderConfig,
                 x_embeds: List[AdvancedEmbeddingLayer.AdvancedEmbeddingLayerConfig],
                 num_decoders: int,
                 num_combined: int,
                 output_dim, **kwargs):
        super().__init__()
        embed_dim = decoder_config["embed_dim"]
        self.embedding = nn.Linear(embed_dim * len(x_embeds), embed_dim)

        # Define the LSTM with the specified number of layers
        self.rnn = nn.LSTM(
            input_size=embed_dim,
            hidden_size=embed_dim,
            num_layers=num_decoders,
            dropout=decoder_config["dropout"],
            batch_first=True
        )

        # while channel_wised_embed_dim 0, it is standard RNN, but we maintain the same signature here
        for input_layer in x_embeds:
            input_layer["channel_wised_embed_dim"] = 0
        self.input_layers = nn.ModuleList(
            [AdvancedEmbeddingLayer.from_config(**input_layer) for input_layer in x_embeds])

        self.attn_pooling = AttentionPoolingLayer(
            value_projection=ResidualFFN(input=decoder_config['embed_dim'],
                                         output=output_dim,
                                         layers_count=num_combined,
                                         d_ff=decoder_config['d_ff'],
                                         d_model=decoder_config['embed_dim'],
                                         dropout=decoder_config['dropout']),
            gate_projection=ResidualFFN(input=decoder_config['embed_dim'],
                                        output=1,
                                        layers_count=num_combined,
                                        d_ff=decoder_config['d_ff'],
                                        d_model=decoder_config['embed_dim'],
                                        dropout=decoder_config['dropout'])
        )

    def forward(self, x: List[Tensor], mask: Optional[List[Optional[Tensor]]] = None) -> List[Tensor]:

        x: List[Tensor] = [mod(x_i) for mod, x_i in zip(self.input_layers, x)]
        x: Tensor = torch.cat(x, dim=-1)

        # Pass through the embedding layer to match the RNN input size
        x_emb: Tensor = self.embedding(x)
        if mask is not None:
            mask = torch.stack(mask, dim=-1).all(dim=-1)
        else:
            mask = torch.ones(x.size(0), x.size(1), device=x.device).bool()

        # Pass through the LSTM
        x_emb, _ = self.rnn(x_emb)  # [b,t,d]
        x_emb = self.attn_pooling(x_emb, mask)
        return [x_emb]


class EstimationTransformerModel(nn.Module):
    def __init__(self,
                 decoder_config: Decoder.DecoderConfig,
                 x_embeds: List[AdvancedEmbeddingLayer.AdvancedEmbeddingLayerConfig],
                 num_decoders: int,
                 num_combined: int,
                 output_dim, **kwargs):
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
        self.embedding = nn.Linear(embed_dim * len(x_embeds), attention_embed_dim * decoder_config["num_heads"])
        self.input_layers = nn.ModuleList(
            [AdvancedEmbeddingLayer.from_config(**input_layer) for input_layer in x_embeds])
        self.attn_pooling = AttentionPoolingLayer(
            value_projection=ResidualFFN(input=attention_embed_dim * decoder_config["num_heads"],
                                         output=output_dim,
                                         layers_count=num_combined,
                                         d_ff=decoder_config['d_ff'],
                                         d_model=decoder_config['embed_dim'],
                                         dropout=decoder_config['dropout']),
            gate_projection=ResidualFFN(input=attention_embed_dim * decoder_config["num_heads"],
                                        output=1,
                                        layers_count=num_combined,
                                        d_ff=decoder_config['d_ff'],
                                        d_model=decoder_config['embed_dim'],
                                        dropout=decoder_config['dropout'])
        )

    def forward(self, x: List[Tensor], mask: Optional[List[Optional[Tensor]]] = None) -> List[Tensor]:
        # Concat x and c
        x = [mod(x_i) for mod, x_i in zip(self.input_layers, x)]
        x = torch.cat(x, dim=-1)
        x = self.embedding(x)

        if mask is not None:
            mask = torch.stack(mask, dim=-1).all(dim=-1)
        else:
            mask = torch.ones(x.size(0), x.size(1), device=x.device).bool()

        # Pass through the transformer model
        x = self.model(x, attention_mask=mask)

        x = x.last_hidden_state
        x = self.attn_pooling(x, mask)

        return [x]
