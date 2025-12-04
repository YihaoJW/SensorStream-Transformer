from typing import List

import torch
from torch import nn, Tensor


class UncertainMSE(nn.Module):
    def __init__(self, count: int, weight_constrain: float = 3):
        super().__init__()
        self.error_dim = count
        self.weight_constrain = weight_constrain
        self.log_weight = nn.Parameter(torch.zeros(count))
        self.log_weight.register_hook(self._constrain_weight)

    def _constrain_weight(self, grad: Tensor) -> Tensor:
        with torch.no_grad():
            self.log_weight.data = torch.clamp(self.log_weight.data, min=-self.weight_constrain,
                                               max=self.weight_constrain)
        return grad

    def forward(self, input: List[Tensor], target: List[Tensor]) -> Tensor:
        loss = [torch.nn.functional.mse_loss(input[i], target[i]) for i in range(self.error_dim)]
        loss = torch.stack(loss)
        weight = 1 / (2 * torch.exp(self.log_weight) ** 2)
        loss = loss * weight
        return loss.mean() + self.log_weight.mean()


class UncertainCCE(nn.Module):
    def __init__(self, count: int, weight_constrain: float = 3):
        super().__init__()
        self.error_dim = count
        self.weight_constrain = weight_constrain
        self.log_weight = nn.Parameter(torch.zeros(count))
        self.log_weight.register_hook(self._constrain_weight)

    def _constrain_weight(self, grad: Tensor) -> Tensor:
        with torch.no_grad():
            self.log_weight.data = torch.clamp(self.log_weight.data, min=-self.weight_constrain,
                                               max=self.weight_constrain)
        return grad

    def forward(self, input: List[Tensor], target: List[Tensor]) -> Tensor:
        loss = [torch.nn.functional.cross_entropy(input[i], target[i]) for i in range(self.error_dim)]
        loss = torch.stack(loss)
        weight = 1 / (torch.exp(self.log_weight) ** 2)
        loss = loss * weight
        return loss.mean() + self.log_weight.mean()
