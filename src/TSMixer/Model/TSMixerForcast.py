from typing import List, TypedDict

import torch
from torch import nn, Tensor

from DLTransformer.Model import AdvancedEmbeddingLayer, Decoder, AdvancedOutputLayer
from .TSMixer import MixerLayer


class TSMixerModelForcast(nn.Module):
    """
    CroSSL Model
    """

    class TSMixerModelConfig(TypedDict, total=True):
        """
        Typed Dict for Estimation Model config input
        """
        x_embeds: List[AdvancedEmbeddingLayer.AdvancedEmbeddingLayerConfig]
        decoder_config: Decoder.DecoderConfig
        num_decoders: int
        num_combined: int
        output_dim: int

    def __init__(self,
                 decoder_config: Decoder.DecoderConfig,
                 x_embeds: List[AdvancedEmbeddingLayer.AdvancedEmbeddingLayerConfig],
                 num_decoders: int,
                 output_layers: List[AdvancedOutputLayer.AdvancedOutputLayerConfig],
                 input_time_steps=4096,
                 output_time_steps=1, **kwargs) -> None:
        super().__init__()
        self.embed_x_layers = nn.ModuleList([AdvancedEmbeddingLayer.from_config(**x_embed) for x_embed in x_embeds])
        self.output_layers = nn.ModuleList(
            [AdvancedOutputLayer.from_config(**output_layer) for output_layer in output_layers])
        self.input_embedding = nn.Linear(decoder_config['embed_dim'] * len(x_embeds), decoder_config['embed_dim'])
        self.TSMixer_layers = nn.ModuleList(
            [MixerLayer(
                L=input_time_steps,
                C=decoder_config['embed_dim'],
                dropout=decoder_config['dropout']
            ) for _ in range(num_decoders)])
        self.time_projection = nn.Linear(input_time_steps, output_time_steps)
        self.max_length = output_time_steps
        self.output_time_steps = output_time_steps

    def input_processing(self, x: List[Tensor], mask: List[Tensor] = None) -> Tensor:
        x_l = [embed_layer(x_i) for embed_layer, x_i in zip(self.embed_x_layers, x)]
        x = torch.cat(x_l, dim=-1)
        x = self.input_embedding(x)
        return x

    def output_processing(self, x: Tensor) -> List[Tensor]:
        return [output_layer(x) for output_layer in self.output_layers]

    def forward(self, x: List[Tensor], mask: List[Tensor] = None) -> list[Tensor]:
        x = self.input_processing(x, mask=mask)
        for layer in self.TSMixer_layers:
            x = layer.forward(x)  # shape (B, L, C)
        # project time to output time steps
        x = self.time_projection(x.transpose(1, 2)).transpose(1, 2)
        x_out = self.output_processing(x)
        return x_out
