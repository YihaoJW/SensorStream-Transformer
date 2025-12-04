import logging
from typing import List, Optional

import torch
from torch import nn, Tensor

from ..EstimationModel import EstimationModelBackbone
from ..FeatureEmbeddingLayers import AdvancedEmbeddingLayer, AdvancedOutputLayer
from ..ResiFFN import ResidualFFN
from ...Model.AttentionModels import Decoder


class DSSEEstimationModel(EstimationModelBackbone):
    # Basic 2 inputs feature, Linear to embedding, add positional encoding and multiple cascaded decoder
    class DSSEEstimationModelConfig(EstimationModelBackbone.Backbone, total=True):
        """
        Typed Dict for Estimation Model config input
        """
        x_embeds: List[AdvancedEmbeddingLayer.AdvancedEmbeddingLayerConfig]
        num_combined: int
        output_layers: List[AdvancedOutputLayer.AdvancedOutputLayerConfig]

    def __init__(self,
                 decoder_config: Decoder.DecoderConfig,
                 num_decoders: int,
                 x_embeds: List[AdvancedEmbeddingLayer.AdvancedEmbeddingLayerConfig],
                 num_combined: int,
                 output_layers: List[AdvancedOutputLayer.AdvancedOutputLayerConfig],
                 deep_norm: bool = False) -> None:
        super().__init__(decoder_config=decoder_config, num_decoders=num_decoders, deep_norm=deep_norm)
        logging.info(f"Length of x_embeds: {len(x_embeds)}, Length of output_layers: {len(output_layers)}")
        self.embed_x_layers = nn.ModuleList([AdvancedEmbeddingLayer.from_config(**x_embed) for x_embed in x_embeds])

        self.outputFFN = ResidualFFN(input=decoder_config['embed_dim'] * len(x_embeds),
                                     output=decoder_config['embed_dim'],
                                     layers_count=num_combined,
                                     d_ff=decoder_config['d_ff'],
                                     d_model=decoder_config['embed_dim'],
                                     dropout=decoder_config['dropout'])
        self.output_layers = nn.ModuleList(
            [AdvancedOutputLayer.from_config(**output_layer) for output_layer in output_layers])

    def input_processing(self, x: List[Tensor], mask: Optional[List[Optional[Tensor]]] = None) -> List[Tensor]:
        return [embed_layer(x_i) for embed_layer, x_i in zip(self.embed_x_layers, x)]

    def output_processing(self, x: List[Tensor], mask: Optional[List[Optional[Tensor]]] = None) -> List[Tensor]:
        x = torch.cat(x, dim=-1)
        x: Tensor = self.outputFFN(x)
        return [mod(x) for mod in self.output_layers]


class DSSEEstimationImputation(DSSEEstimationModel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert len(self.embed_x_layers) == len(self.output_layers), "Number of input and output layers must be the same"

    def output_processing(self, x: List[Tensor], mask: Optional[List[Optional[Tensor]]] = None) -> List[Tensor]:
        x_cat = torch.cat(x, dim=-1)
        x_compressed = self.outputFFN(x_cat)
        return [mod(x_compressed + x_i) for mod, x_i in zip(self.output_layers, x)]


class DSSEEstimationI2E(DSSEEstimationModel):
    def output_processing(self, x: List[Tensor], mask: Optional[List[Optional[Tensor]]] = None) -> List[Tensor]:
        x_cat = torch.cat(x, dim=-1)
        x_compressed = self.outputFFN(x_cat)
        return [mod(x_compressed) for mod in self.output_layers]
