from typing import TypedDict

import torch
from torch import nn as nn, Tensor


class SimpleEmbeddingLayer(nn.Module):
    """
    A simple embedding layer when channel_wised_embed_dim == 0.
    Only a single linear transformation is used.
    """

    def __init__(self, feature_embed_dim: int):
        super().__init__()
        self.linear_bypass = nn.LazyLinear(feature_embed_dim)

    def forward(self, x: Tensor) -> Tensor:
        # Flatten the last two dims for consistency if needed
        x_in = x.flatten(-2)
        return self.linear_bypass(x_in)


class AdvancedEmbeddingLayer(nn.Module):
    """
    This layer first maps each single value channel to embedding space, and later embedding in all input channels
    """

    class AdvancedEmbeddingLayerConfig(TypedDict, total=True):
        """
        Typed Dict for Advanced Embedding Layer config input
        """
        feature_embed_dim: int
        channel_wised_embed_dim: int

    def __init__(self, feature_embed_dim: int, channel_wised_embed_dim: int = 8):
        super().__init__()
        # that means we enable AdvancedEmbedding using traditional embedding
        self.channel_wised_embed_layer = nn.Sequential(
            nn.LazyLinear(channel_wised_embed_dim),
            nn.LayerNorm(channel_wised_embed_dim),
            nn.ReLU(),
            nn.LazyLinear(channel_wised_embed_dim),
            nn.LayerNorm(channel_wised_embed_dim),
        )
        self.feature_embed_compressor = nn.LazyLinear(feature_embed_dim)
        self.final_embed_layer = nn.LazyLinear(feature_embed_dim)
        self.linear_bypass = nn.LazyLinear(feature_embed_dim)
        self.final_layer_norm = nn.LayerNorm(feature_embed_dim)

    @classmethod
    def from_config(cls, feature_embed_dim: int, channel_wised_embed_dim: int = 8):
        """
        Factory method that returns either:
          - SimpleEmbeddingLayer if channel_wised_embed_dim == 0
          - AdvancedEmbeddingLayer otherwise
        """
        if channel_wised_embed_dim == 0:
            return SimpleEmbeddingLayer(feature_embed_dim)
        return cls(feature_embed_dim, channel_wised_embed_dim)

    def forward(self, x: Tensor) -> Tensor:
        # x shape [B, T, C, C2] ->
        # [B, T, C/2, channel_wised_embed_dim] ->
        # [B, T, feature_embed_dim, channel_wised_embed_dim] ->
        # [B, T, feature_embed_dim]
        x_in = x.flatten(-2)  # Shape [B, T, C * C2]
        x = self.channel_wised_embed_layer(x)  # Shape [B, T, C, channel_wised_embed_dim]
        x = x.transpose(-1, -2)  # Shape [B, T, channel_wised_embed_dim, C]
        x = self.feature_embed_compressor(x)  # Shape [B, T, channel_wised_embed_dim, feature_embed_dim]
        # Flatten the last two dimensions
        x = x.flatten(-2)  # Shape [B, T, feature_embed_dim * channel_wised_embed_dim]
        x = self.final_embed_layer(x)  # Shape [B, T, feature_embed_dim]
        # Bypass
        return self.final_layer_norm(x + self.linear_bypass(x_in))


class SimpleOutputLayer(nn.Module):
    """
    Bypass-only output:
    [B, T, feature_embed_dim] -> [B, T, output_dim, output_sub_dim]
    """

    def __init__(self, output_dim: int, output_sub_dim: int):
        super().__init__()
        self.residual_layer = nn.LazyLinear(output_dim * output_sub_dim)
        self.output_dim = output_dim
        self.output_sub_dim = output_sub_dim

    def forward(self, x: Tensor) -> Tensor:
        # x shape [B, T, feature_embed_dim]
        x_residual = self.residual_layer(x)  # [B, T, output_dim * output_sub_dim]
        # Unflatten from [B, T, output_dim * output_sub_dim] -> [B, T, output_dim, output_sub_dim]
        return torch.unflatten(x_residual, dim=-1, sizes=(self.output_dim, self.output_sub_dim))


class AdvancedOutputLayer(nn.Module):
    class AdvancedOutputLayerConfig(TypedDict, total=True):
        """
        Typed Dict for Advanced Output Layer config input
        """
        output_dim: int
        output_sub_dim: int
        channel_wised_dim: int

    def __init__(self, output_dim, output_sub_dim, channel_wised_dim):
        """
        Input [B, T, feature_embed_dim] , Return [B, T, output_dim, output_sub_dim]
        [B, T, feature_embed_dim]-> [B, T, feature_embed_dim, 1] -> [B, T, feature_embed_dim, channel_wised_dim]
         -> [B, T, output_dim, channel_wised_dim] -> [B, T, output_dim, output_sub_dim]
        """
        super().__init__()
        self.channel_wised_layer = nn.Sequential(
            nn.LazyLinear(channel_wised_dim),
            nn.LayerNorm(channel_wised_dim),
            nn.ReLU(),
            nn.LazyLinear(channel_wised_dim),
            nn.LayerNorm(channel_wised_dim),
        )
        self.output_dim_adjust = nn.LazyLinear(output_dim)
        self.output_sub_dim_adjust = nn.LazyLinear(output_sub_dim)
        self.residual_layer = nn.LazyLinear(output_dim * output_sub_dim)
        self.output_dim = output_dim
        self.output_sub_dim = output_sub_dim

    @classmethod
    def from_config(cls, output_dim: int, output_sub_dim: int, channel_wised_dim: int = 8):
        """
        Factory method that returns either:
          - SimpleOutputLayer if channel_wised_dim == 0
          - AdvancedOutputLayer otherwise
        """
        if channel_wised_dim == 0:
            return SimpleOutputLayer(output_dim, output_sub_dim)
        return cls(output_dim, output_sub_dim, channel_wised_dim)

    def forward(self, x: Tensor) -> Tensor:
        x_in = x
        x = x.unsqueeze(-1)  # Shape [B, T, feature_embed_dim, 1]
        x = self.channel_wised_layer(x)  # Shape [B, T, feature_embed_dim, channel_wised_dim]
        x = self.output_dim_adjust(x.transpose(-2, -1)).transpose(-2, -1)  # Shape [B, T, output_dim, channel_wised_dim]
        x = self.output_sub_dim_adjust(x)  # Shape [B, T, output_dim, output_sub_dim]
        x_residual = self.residual_layer(x_in)  # Shape [B, T, output_dim * output_sub_dim]
        return x + torch.unflatten(x_residual, dim=-1, sizes=(self.output_dim, -1))
