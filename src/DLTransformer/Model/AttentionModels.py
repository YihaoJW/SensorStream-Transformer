import logging
from typing import Optional, List, Literal
from typing import TypedDict

import torch
import torch.nn as nn
from torch import Tensor
from torchtune import modules


def weight_init_helper(m, gain=1.0):
    if isinstance(m, nn.Linear):
        logging.debug(f"Initializing {m} with gain {gain} by DeepNorm")
        nn.init.xavier_normal_(m.weight, gain=gain)
        if m.bias is not None:
            nn.init.zeros_(m.bias)


class GatedLU(nn.Module):
    def __init__(self, input_dim, hidden_dim, deep_norm=None):
        super().__init__()
        self.linearSLU = nn.Linear(input_dim, hidden_dim)
        self.linearGate = nn.Linear(input_dim, hidden_dim)
        if deep_norm is not None and "beta" in deep_norm:
            self.linearSLU.apply(lambda m: weight_init_helper(m, gain=deep_norm["beta"]))
            self.linearGate.apply(lambda m: weight_init_helper(m, gain=deep_norm["beta"]))

    def forward(self, x):
        slu = self.linearSLU(x)
        gate = self.linearGate(x)
        return slu * torch.sigmoid(gate)


class SwishGLU(nn.Module):
    def __init__(self, input_dim, hidden_dim, deep_norm=None):
        super().__init__()
        self.linear_swish = nn.Linear(input_dim, hidden_dim)
        self.linear_GLU = nn.Linear(input_dim, hidden_dim)
        self.beta = nn.Parameter(torch.ones(1))
        if deep_norm is not None and "beta" in deep_norm:
            self.linear_swish.apply(lambda m: weight_init_helper(m, gain=deep_norm["beta"]))
            self.linear_GLU.apply(lambda m: weight_init_helper(m, gain=deep_norm["beta"]))

    def swish_act(self, x):
        return x * torch.sigmoid(self.beta * x)

    def forward(self, x):
        swish_linear = self.linear_swish(x)
        swish = self.swish_act(swish_linear)
        glu_part = self.linear_GLU(x)

        return swish * glu_part


class LinerWithGelu(nn.Module):
    def __init__(self, input_dim, hidden_dim, deep_norm=None):
        super().__init__()
        self.linear = nn.Linear(input_dim, hidden_dim)
        self.gelu = nn.GELU()
        if deep_norm is not None and "beta" in deep_norm:
            self.linear.apply(lambda m: weight_init_helper(m, gain=deep_norm["beta"]))

    def forward(self, x):
        return self.gelu(self.linear(x))


class AttentionFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int, module_count: int, qk_size: int, heads: int, dropout: float = 0.1,
                 activation_type: Literal["swish_glu", "gelu"] = "swish_glu", deep_norm=None):
        super().__init__()
        self.alpha = 1 if deep_norm is None or "alpha" not in deep_norm else deep_norm["alpha"]
        self.heads = heads
        if activation_type == "swish_glu":
            self.pre_acts = nn.ModuleList([SwishGLU(d_model, d_ff) for _ in range(module_count)])
        elif activation_type == "gelu":
            self.pre_acts = nn.ModuleList([LinerWithGelu(d_model, d_ff) for _ in range(module_count)])
        self.queries = nn.ModuleList([nn.Linear(d_ff, qk_size * heads) for _ in range(module_count)])
        self.keys = nn.ModuleList([nn.Linear(d_ff, qk_size * heads) for _ in range(module_count)])
        self.values = nn.ModuleList([
            nn.Sequential(nn.Dropout(dropout),
                          nn.Linear(d_ff, d_model * heads),
                          ) for _ in range(module_count)])
        self.final = nn.ModuleList([nn.Linear(d_model * heads, d_model) for _ in range(module_count)])

        if deep_norm is not None and "beta" in deep_norm:
            for layer_i in self.keys:
                layer_i.apply(lambda m: weight_init_helper(m, gain=1.0))
            for layer_i in self.queries:
                layer_i.apply(lambda m: weight_init_helper(m, gain=1.0))
            for models in self.values:
                for sub_l in models.modules():
                    sub_l.apply(lambda m: weight_init_helper(m, gain=deep_norm["beta"]))
            for linear_model in self.final:
                linear_model.apply(lambda m: weight_init_helper(m, gain=deep_norm["beta"]))

        self.layers_norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(module_count)])

    def forward(self, x: List[torch.Tensor]) -> List[torch.Tensor]:
        # X must match the number of modules
        x_originals = [x_i for x_i in x]
        x_pre_acts = [pre_act(x_i) for pre_act, x_i in zip(self.pre_acts, x)]
        # shape (B,T,d_ff)
        x_queries = torch.stack(
            [torch.unflatten(mod(x_i), dim=-1, sizes=(self.heads, -1)) for mod, x_i in zip(self.queries, x_pre_acts)],
            dim=-2)
        x_keys = torch.stack(
            [torch.unflatten(mod(x_i), dim=-1, sizes=(self.heads, -1)) for mod, x_i in zip(self.keys, x_pre_acts)],
            dim=-2)
        x_values = torch.stack(
            [torch.unflatten(mod(x_i), dim=-1, sizes=(self.heads, -1)) for mod, x_i in zip(self.values, x_pre_acts)],
            dim=-2)
        attn = nn.functional.scaled_dot_product_attention(query=x_queries, key=x_keys, value=x_values)
        # Shape (B,T, ffn_heads, module_count, d_model)
        x = [mod(x_i.flatten(-2, -1)) for mod, x_i in zip(self.final, torch.unbind(attn, dim=-2))]
        # Residual and layer norm
        return [mod(x_i + x_original_i * self.alpha) for mod, x_i, x_original_i in
                zip(self.layers_norms, x, x_originals)]


class WarpedCasualSelfAttention(nn.Module):
    """
    Warp Casual Self Attention, include projection layer and positional encoding and everything
    """

    def __init__(self, embed_dim: int,
                 attn_embed_dim: int,
                 query_ratio: int,
                 kv_heads: int,
                 max_seq_len: int = 4096,
                 attn_dropout: float = 0.0,
                 deep_norm: Optional[dict] = None,
                 **kwargs):
        super().__init__(**kwargs)
        self.alpha = 1 if deep_norm is None or "alpha" not in deep_norm else deep_norm["alpha"]
        num_heads = kv_heads * query_ratio
        self.q_proj = nn.Linear(embed_dim, attn_embed_dim * num_heads)
        self.k_proj = nn.Linear(embed_dim, attn_embed_dim * kv_heads)
        self.v_proj = nn.Linear(embed_dim, attn_embed_dim * kv_heads)
        self.output_proj = nn.Linear(attn_embed_dim * num_heads, embed_dim)

        if deep_norm is not None and "beta" in deep_norm:
            self.q_proj.apply(lambda m: weight_init_helper(m, gain=1.0))
            self.k_proj.apply(lambda m: weight_init_helper(m, gain=1.0))
            self.v_proj.apply(lambda m: weight_init_helper(m, gain=deep_norm["beta"]))
            self.output_proj.apply(lambda m: weight_init_helper(m, gain=deep_norm["beta"]))

        self.pos = modules.RotaryPositionalEmbeddings(attn_embed_dim, max_seq_len=max_seq_len)
        self.attn = modules.MultiHeadAttention(
            embed_dim=attn_embed_dim * num_heads,  # num_heads * head_dim
            num_heads=num_heads,
            num_kv_heads=kv_heads,  # same as MHA Small model
            head_dim=attn_embed_dim,
            attn_dropout=attn_dropout,
            max_seq_len=max_seq_len,
            q_proj=self.q_proj,
            k_proj=self.k_proj,
            v_proj=self.v_proj,
            pos_embeddings=self.pos,
            output_proj=self.output_proj,
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: Tensor, key_padding_mask: Optional[Tensor] = None, **kwargs) -> Tensor:
        # Use Checkpoint to save memory
        # x_attn = checkpoint(self.attn, x, key_padding_mask, use_reentrant=False)
        # Direct call for debugging
        if key_padding_mask is None:
            key_padding_mask = torch.ones(x.size(0), x.size(1), device=x.device).bool()
        key_padding_mask = self.gen_self_attention_mask(key_padding_mask)
        x_attn = self.attn(x, x, mask=key_padding_mask)
        return self.norm(x * self.alpha + x_attn)

    @staticmethod
    def gen_self_attention_mask(x_mask: Tensor) -> Tensor:
        casual_mask = torch.tril(torch.ones(x_mask.size(-1), x_mask.size(-1), device=x_mask.device), diagonal=0).bool()
        padding_mask = x_mask.unsqueeze(-2) & x_mask.unsqueeze(-1)
        # ic(x_mask.device, padding_mask.device)
        mask = torch.logical_and(casual_mask, padding_mask)
        return mask


class Decoder(nn.Module):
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
        time_sequence_method: Literal["transformer", "lstm"]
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
                 time_sequence_method: Literal["transformer", "lstm"] = "transformer",
                 activation_type: Literal["swish_glu", "gelu"] = "swish_glu",
                 deep_norm: Optional[dict] = None,
                 **kwargs):
        super().__init__(**kwargs)
        if time_sequence_method not in ["transformer", "lstm"]:
            raise ValueError("time_sequence_method must be 'transformer' or 'lstm'")
        self.self_attn = nn.modules.ModuleList([
            WarpedCasualSelfAttention(embed_dim=embed_dim,
                                      attn_embed_dim=attn_embed_dim,
                                      query_ratio=query_ratio,
                                      kv_heads=num_heads,
                                      attn_dropout=attn_dropout,
                                      deep_norm=deep_norm) if time_sequence_method == "transformer" else
            WarpedLSTM(embed_dim=embed_dim, dropout=dropout)
            for _ in range(modules_count)])
        self.ffn = AttentionFFN(d_model=embed_dim, d_ff=d_ff, module_count=modules_count, heads=ffn_heads,
                                qk_size=ffn_qk_size,
                                dropout=dropout,
                                activation_type=activation_type,
                                deep_norm=deep_norm)

    def forward(self, x: List[Tensor], x_padding_mask: Optional[List[Optional[Tensor]]] = None, ) -> List[Tensor]:
        if x_padding_mask is None:
            x_padding_mask = [None] * len(x)
        # Self Attention
        x = [attn(x_i, key_padding_mask=mask) for attn, x_i, mask in zip(self.self_attn, x, x_padding_mask)]
        # Feed Forward
        x = self.ffn(x)
        return x


class WarpedLSTM(nn.Module):

    def __init__(self, embed_dim: int, dropout: float = 0.0, **kwargs):
        super().__init__(**kwargs)
        self.lstm = nn.LSTM(input_size=embed_dim,
                            hidden_size=embed_dim,
                            num_layers=1,
                            batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(embed_dim)

    def forward(self, x: Tensor, key_padding_mask: Optional[Tensor] = None) -> Tensor:
        if key_padding_mask is not None:
            x = x.masked_fill(~key_padding_mask.unsqueeze(-1), 0)
        x_in = x
        x, _ = self.lstm(x)
        x = self.dropout(x)
        x = self.layer_norm(x + x_in)
        if key_padding_mask is None:
            return x
        else:
            return x.masked_fill(~key_padding_mask.unsqueeze(-1), 0)


class AttentionPoolingLayer(nn.Module):
    def __init__(self,
                 value_projection: nn.Module,
                 gate_projection: nn.Module,
                 ):
        super().__init__()
        self.value_projection = value_projection
        self.gate_projection = gate_projection  # output should be 1

    def forward(self, x: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        # mask is a tensor of shape [b, t]
        value = self.value_projection(x)
        gate_logits: Tensor = self.gate_projection(x)
        # gate_logits has shape [b, t, 1]
        if mask is not None:
            gate_logits = gate_logits.masked_fill(~mask.unsqueeze(-1), float("-inf"))
            x = value.masked_fill(~mask.unsqueeze(-1), 0)
            total_bits = mask.sum(dim=-1, keepdim=True)
        else:
            total_bits = x.size(-2)
        gate = torch.softmax(gate_logits, dim=-2)  # shape [b, t, 1]
        pooled = (value * gate).sum(dim=-2)
        # Linear residual connection (mean by mask)
        x_mean = x.sum(dim=-2) / total_bits
        return x_mean + pooled
