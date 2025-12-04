from typing import Optional

from torch import nn

from .AttentionModels import weight_init_helper


class ResidualFFNCore(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1, deep_norm: Optional[dict] = None):
        super().__init__()
        self.models = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.ReLU(),
        )
        self.norm = nn.LayerNorm(d_model)
        if deep_norm is None:
            self.alpha = 1.0
        else:
            self.alpha = deep_norm['alpha']
            for layer in self.models.modules():
                layer.apply(lambda m: weight_init_helper(m, gain=deep_norm['beta']))

    def forward(self, x):
        return self.norm(x * self.alpha + self.models(x))


class ResidualFFN(nn.Module):
    """
    Add input output linear layer core is ResidualFFNCore
    """

    def __init__(self,
                 input: int,
                 output: int,
                 layers_count: int,
                 d_model: int,
                 d_ff: int,
                 dropout: float = 0.1,
                 deep_norm: Optional[dict] = None):
        super().__init__()
        self.input = nn.Linear(input, d_model)
        self.output = nn.Linear(d_model, output)
        self.layers = nn.Sequential(
            *[ResidualFFNCore(d_model, d_ff, dropout, deep_norm=deep_norm) for _ in range(layers_count)])

    def forward(self, x):
        x = self.input(x)
        x = self.layers(x)
        return self.output(x)
