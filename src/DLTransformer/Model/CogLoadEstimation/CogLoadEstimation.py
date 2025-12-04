from typing import List, Optional

import torch
from torch import nn, Tensor

from ..AttentionModels import Decoder, AttentionPoolingLayer
from ..EstimationModel import EstimationModelBackbone
from ..FeatureEmbeddingLayers import AdvancedEmbeddingLayer
from ..ResiFFN import ResidualFFN


class CogLoadEstimationModel(EstimationModelBackbone):
    # Basic 2 inputs feature, Linear to embedding, add positional encoding and multiple cascaded decoder
    class CogLoadEstimationModelConfig(EstimationModelBackbone.Backbone, total=True):
        """
        Typed Dict for Estimation Model config input
        """
        x_embeds: List[AdvancedEmbeddingLayer.AdvancedEmbeddingLayerConfig]
        num_combined: int
        output_dim: int

    def __init__(self,
                 decoder_config: Decoder.DecoderConfig,
                 num_decoders: int,
                 x_embeds: List[AdvancedEmbeddingLayer.AdvancedEmbeddingLayerConfig],
                 num_combined: int,
                 output_dim: int,
                 deep_norm: bool = False) -> None:
        super().__init__(decoder_config=decoder_config, num_decoders=num_decoders, deep_norm=deep_norm)

        self.embed_x_layers = nn.ModuleList([AdvancedEmbeddingLayer.from_config(**x_embed) for x_embed in x_embeds])

        self.attn_pooling = AttentionPoolingLayer(
            value_projection=ResidualFFN(input=decoder_config['embed_dim'] * len(x_embeds),
                                         output=decoder_config['embed_dim'],
                                         layers_count=num_combined,
                                         d_ff=decoder_config['d_ff'],
                                         d_model=decoder_config['embed_dim'],
                                         dropout=decoder_config['dropout']),
            gate_projection=ResidualFFN(input=decoder_config['embed_dim'] * len(x_embeds),
                                        output=1,
                                        layers_count=num_combined,
                                        d_ff=decoder_config['d_ff'],
                                        d_model=decoder_config['embed_dim'],
                                        dropout=decoder_config['dropout'])
        )
        self.final_linear = nn.Linear(decoder_config['embed_dim'], output_dim)

    def input_processing(self, x: List[Tensor], mask: Optional[List[Optional[Tensor]]] = None) -> List[Tensor]:
        return [embed_layer(x_i) for embed_layer, x_i in zip(self.embed_x_layers, x)]

    def output_processing(self, x: List[Tensor], mask: Optional[List[Optional[Tensor]]] = None) -> List[Tensor]:
        x = torch.cat(x, dim=-1)
        # reduce list mask by and operation
        # mask has shape [b, t]
        # x has shape [b, t, d]
        if mask is not None:
            mask = torch.stack(mask, dim=-1).all(dim=-1)
        else:
            mask = torch.ones(x.size(0), x.size(1), device=x.device).bool()
        x: Tensor = self.attn_pooling(x, mask)
        x = self.final_linear(x)
        return [x]
