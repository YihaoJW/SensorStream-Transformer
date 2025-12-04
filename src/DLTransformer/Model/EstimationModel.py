from abc import abstractmethod, ABC
from typing import List, Optional
from typing import TypedDict

import torch
import torch.nn as nn
from torch import Tensor

from .AttentionModels import Decoder
from .FeatureEmbeddingLayers import AdvancedEmbeddingLayer, AdvancedOutputLayer
from .ResiFFN import ResidualFFN


class EstimationModelBackbone(nn.Module, ABC):
    # Basic 2 inputs feature, Linear to embedding, add positional encoding and multiple cascaded decoder
    class Backbone(TypedDict, total=True):
        """
        Typed Dict for Estimation Model config input
        """
        decoder_config: Decoder.DecoderConfig
        num_decoders: int
        deep_norm: bool

    def __init__(self,
                 decoder_config: Decoder.DecoderConfig,
                 num_decoders: int,
                 deep_norm: bool = False) -> None:
        super().__init__()
        deep_norm_config = None
        if deep_norm:
            deep_norm_config = {"alpha": (num_decoders * 2) ** 0.25, "beta": (num_decoders * 8) ** (-0.25)}
        self.decoder = nn.ModuleList(
            [Decoder(**decoder_config, deep_norm=deep_norm_config) for _ in range(num_decoders)])
        # Log the configuration
        self.decoder_config = decoder_config
        self.num_decoders = num_decoders

    @abstractmethod
    def input_processing(self, x: List[Tensor], mask: Optional[List[Optional[Tensor]]] = None) -> List[Tensor]:
        raise NotImplementedError

    @abstractmethod
    def output_processing(self, x: List[Tensor], mask: Optional[List[Optional[Tensor]]] = None) -> List[Tensor]:
        raise NotImplementedError

    def forward(self, x: List[Tensor], mask: Optional[List[Optional[Tensor]]] = None) -> List[Tensor]:
        x = self.input_processing(x, mask=mask)
        # Embedding
        for decoder in self.decoder:
            x = decoder(x, x_padding_mask=mask)
        x = self.output_processing(x, mask=mask)
        return x


class EstimationModel(EstimationModelBackbone):
    # Basic 2 inputs feature, Linear to embedding, add positional encoding and multiple cascaded decoder
    class EstimationModelConfig(EstimationModelBackbone.Backbone, total=True):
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
                 output_layers: List[AdvancedOutputLayer.AdvancedOutputLayerConfig]):
        super().__init__(decoder_config=decoder_config, num_decoders=num_decoders)

        self.embed_x_layers = nn.ModuleList([AdvancedEmbeddingLayer.from_config(**x_embed) for x_embed in x_embeds])

        self.outputFFN = ResidualFFN(input=decoder_config['embed_dim'] * len(x_embeds),
                                     output=decoder_config['embed_dim'],
                                     layers_count=num_combined,
                                     d_model=decoder_config['embed_dim'],
                                     d_ff=decoder_config['d_ff'],
                                     dropout=decoder_config['dropout'])

        self.output_layers = nn.ModuleList(
            [AdvancedOutputLayer.from_config(**output_dim) for output_dim in output_layers])

    def input_processing(self, x: List[Tensor], mask: Optional[List[Optional[Tensor]]] = None) -> List[Tensor]:
        return [embed(x_i) for embed, x_i in zip(self.embed_x_layers, x)]

    def output_processing(self, x: List[Tensor], mask: Optional[List[Optional[Tensor]]] = None) -> List[Tensor]:
        uni = torch.cat(x, dim=-1)
        uni = self.outputFFN(uni)
        return [output(uni) for output in self.output_layers]
