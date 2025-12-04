from typing import List, TypedDict, Optional, Literal

import torch
from torch import nn, Tensor

from DLTransformer.Model import AdvancedEmbeddingLayer
from DLTransformer.Model.AttentionModels import WarpedCasualSelfAttention, AttentionPoolingLayer
from DLTransformer.Model.ResiFFN import ResidualFFNCore, ResidualFFN


class MBTAttention(WarpedCasualSelfAttention):
    """
    The MBT Attention module
    """

    # override max sequence length to 4096*4 which is max_seq_len in WarpedCasualSelfAttention to 4096 * 4
    def __init__(self, *args, **kwargs):
        if "max_seq_len" in kwargs:
            super().__init__(*args, **kwargs)
        else:
            kwargs["max_seq_len"] = 4096 * 4
            super().__init__(*args, **kwargs)

    def forward(self, x: Tensor, full_mask: Tensor = None, **kwargs) -> Tensor:
        # Use Checkpoint to save memory
        # x_attn = checkpoint(self.attn, x, key_padding_mask, use_reentrant=False)
        # Direct call for debugging
        if full_mask is None:
            raise ValueError("full_mask is None is not allowed in MBT")
        x_attn = self.attn(x, x, mask=full_mask)
        return self.norm(x * self.alpha + x_attn)

    @staticmethod
    def gen_self_attention_mask(x_mask: Tensor) -> Tensor:
        raise NotImplementedError("MBT Attention does not support self attention mask generation")


class MBTDecoder(nn.Module):
    class DecoderConfig(TypedDict, total=False):
        """
        Typed Dict for Decoder config input
        Num_head is KV head in GQA module
        """
        embed_dim: int
        num_heads: int
        d_ff: int
        dropout: float
        attn_dropout: float
        modules_count: int
        query_ratio: int
        attn_embed_dim: int
        ffn_qk_size: int
        ffn_heads: int
        time_sequence_method: Literal["transformer"]
        activation_type: Literal["swish_glu", "gelu"]

    def __init__(self, embed_dim: int,
                 num_heads: int,
                 d_ff: int,
                 query_ratio: int,
                 attn_embed_dim: int,
                 modules_count: int,
                 ffn_qk_size: int,
                 ffn_heads: int,
                 dropout: float = 0.1,
                 attn_dropout: float = 0.0,
                 time_sequence_method: Literal["transformer"] = "transformer",
                 activation_type: Literal["swish_glu", "gelu"] = "swish_glu",
                 deep_norm: Optional[dict] = None,
                 **kwargs):
        super().__init__(**kwargs)
        if time_sequence_method not in ["transformer"]:
            raise ValueError("time_sequence_method must be 'transformer")
        self.self_attn = MBTAttention(embed_dim=embed_dim,
                                      attn_embed_dim=attn_embed_dim,
                                      query_ratio=query_ratio,
                                      kv_heads=num_heads,
                                      attn_dropout=attn_dropout,
                                      deep_norm=deep_norm)

        self.ffn = ResidualFFNCore(d_model=embed_dim, d_ff=d_ff,
                                   dropout=dropout,
                                   deep_norm=deep_norm)

    def forward(self, x: Tensor, attn_mask: Tensor = None) -> List[Tensor]:
        if attn_mask is None:
            raise ValueError("attn_mask is None is not allowed in MBT")
        # Self-Attention
        x = self.self_attn(x, full_mask=attn_mask)
        # Feed Forward
        x = self.ffn(x)
        return x


class MBTModel(nn.Module):
    """
    Typed Dict for Estimation Model config input
    """
    x_embeds: List[AdvancedEmbeddingLayer.AdvancedEmbeddingLayerConfig]
    num_combined: int
    output_dim: int

    def __init__(self,
                 decoder_config: MBTDecoder.DecoderConfig,
                 num_decoders: int,
                 x_embeds: List[AdvancedEmbeddingLayer.AdvancedEmbeddingLayerConfig],
                 num_combined: int,
                 output_dim: int,
                 bottle_neck_count: int = 32,
                 deep_norm: bool = False) -> None:
        super().__init__()
        deep_norm_config = None
        if deep_norm is True:
            deep_norm_config = {"alpha": (num_decoders * 2) ** 0.25, "beta": (num_decoders * 8) ** (-0.25)}
        self.decoder = nn.ModuleList(
            [MBTDecoder(**decoder_config, deep_norm=deep_norm_config) for _ in range(num_decoders)])
        # Log the configuration
        self.decoder_config = decoder_config
        self.num_decoders = num_decoders
        self.embed_x_layers = nn.ModuleList([AdvancedEmbeddingLayer.from_config(**x_embed) for x_embed in x_embeds])
        self.attn_pooling = AttentionPoolingLayer(
            value_projection=ResidualFFN(input=decoder_config['embed_dim'],
                                         output=decoder_config['embed_dim'],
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
        self.bottle_neck_count = bottle_neck_count
        # register a trainable parameter for bottleneck shared weight it has shape (bottle_neck_count, embed_dim)
        self.bottle_neck_weight = nn.Parameter(torch.randn(bottle_neck_count, decoder_config['embed_dim']))
        self.final_linear = nn.Linear(decoder_config['embed_dim'], output_dim)

    @staticmethod
    def generate_attn_mask(
            sequence_mask: List[Tensor],
            bottle_mask: Tensor,
            dtype: torch.dtype = torch.bool) -> Tensor:
        if not sequence_mask:
            raise ValueError("`task_valid` cannot be empty")

        B = sequence_mask[0].size(0)
        Ts = [m.size(1) for m in sequence_mask]
        M = bottle_mask.size(1)
        L = sum(Ts) + M
        dev = sequence_mask[0].device
        # Result (start fully zero = “masked”)
        mask = torch.zeros(B, L, L, dtype=torch.bool, device=dev)
        # Pre‑compute broadcasted
        bn_row = bottle_mask.unsqueeze(2)  # (B, M, 1)
        bn_col = bottle_mask.unsqueeze(1)  # (B, 1, M)

        bn_start = sum(Ts)  # slice where bottleneck begins

        cursor = 0
        for m in sequence_mask:
            Ti = m.size(1)
            sl = slice(cursor, cursor + Ti)
            row = m.unsqueeze(2)  # (B, Ti, 1)
            col = m.unsqueeze(1)  # (B, 1, Ti)
            # 1) intra‑modality block
            mask[:, sl, sl] = row & col
            # 2) task -> bottleneck
            mask[:, sl, bn_start:] = row & bn_col
            # 3) bottleneck -> task
            mask[:, bn_start:, sl] = bn_row & col
            cursor += Ti
        # 4) bottleneck <-> bottleneck
        mask[:, bn_start:, bn_start:] = bn_row & bn_col

        return mask.to(dtype)

    def forward(self, x: List[Tensor], mask: Optional[List[Optional[Tensor]]] = None) -> List[Tensor]:
        x = self.input_processing(x, mask=mask)
        # Generate bottleneck mask (B,T)
        bottle_neck_mask = torch.ones(x[0].size(0), self.bottle_neck_count, device=x[0].device).bool()
        # Generate sequence mask (B, T1+T2+T3+bottleNeck) by concat all mask
        full_sequence_mask = torch.cat(mask + [bottle_neck_mask], dim=1)
        attn_mask = self.generate_attn_mask(sequence_mask=mask, bottle_mask=bottle_neck_mask)
        # Broadcast BottleNeck from (bottleNeckCount, embed_dim) to (B, bottleNeckCount, embed_dim)
        shared_bottle_neck = self.bottle_neck_weight.unsqueeze(0).expand(x[0].size(0), -1, -1)
        # Generate full sequence
        x_sequence = torch.cat(x + [shared_bottle_neck], dim=1)

        for decoder in self.decoder:
            decoder: MBTDecoder
            x_sequence = decoder.forward(x_sequence, attn_mask=attn_mask)
        x_ret = self.output_processing(x_sequence, mask=full_sequence_mask)
        return x_ret

    def input_processing(self, x: List[Tensor], mask: Optional[List[Optional[Tensor]]] = None) -> List[Tensor]:
        return [embed_layer(x_i) for embed_layer, x_i in zip(self.embed_x_layers, x)]

    def output_processing(self, x: Tensor, mask: Tensor = None) -> List[Tensor]:
        if mask is None:
            mask = torch.ones(x.size(0), x.size(1), device=x.device).bool()
        x: Tensor = self.attn_pooling(x, mask)
        x = self.final_linear(x)
        return [x]
