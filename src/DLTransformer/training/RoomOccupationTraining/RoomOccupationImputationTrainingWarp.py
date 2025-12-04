from typing import List, Optional, Tuple

import lightning as L
import torch
import torchmetrics
from torch import Tensor, optim
from torch.nn import ModuleDict
from torch.optim.lr_scheduler import StepLR
from torchmetrics import MetricCollection

from .UncertaintyWeighted import UncertainMSE
from ...Model.DSSEEstimation import DSSEEstimationImputation


class TrainingWrap(L.LightningModule):

    def __init__(self, model: DSSEEstimationImputation,
                 lr: float = 1e-5,
                 step_reduce=30,
                 step_gamma=0.1,
                 **kwargs):
        super().__init__()
        self.model = model
        self.lr = lr
        self.step_reduce = step_reduce
        self.step_gamma = step_gamma
        self.criterion = UncertainMSE(count=len(model.output_layers), weight_constrain=3)
        self.train_metrics = torchmetrics.MetricCollection(
            {
                "mae": torchmetrics.MeanAbsoluteError(),
            },
            prefix="train_",
        )
        self.valid_metrics = self.train_metrics.clone(prefix="valid_")

        self.individual_metrics_train: ModuleDict[str, MetricCollection] = ModuleDict()
        self.individual_metrics_valid: ModuleDict[str, MetricCollection] = ModuleDict()

        for i, _ in enumerate(model.output_layers):
            self.individual_metrics_train[str(i)] = torchmetrics.MetricCollection({
                f"output_{i}_mae": torchmetrics.MeanAbsoluteError(),
            }, prefix=f"train_output_{i}_")
            self.individual_metrics_valid[str(i)] = self.individual_metrics_train[str(i)].clone(
                prefix=f"valid_output_{i}_")

    @staticmethod
    def y_shape_adjust(y_hat: List[Tensor], y: List[Tensor]) -> Tuple[Tensor, Tensor]:
        # y_hat has shape(B,T,C1_i,C2_i) y has shape(B,T,C1_i,C2_i) need reshape to B,T,C1_i*C2_i in order to concat
        y_hat_stack = torch.concat([torch.flatten(y_hat_i, start_dim=2) for y_hat_i in y_hat], dim=2)
        y_stack = torch.concat([torch.flatten(y_i, start_dim=2) for y_i in y], dim=2)
        return y_hat_stack, y_stack

    def combined_loss(self, y_hat: List[Tensor], y: List[Tensor]) -> Tensor:
        return self.criterion(input=y_hat, target=y)

    def forward(self, x: List[Tensor], mask: Optional[List[Optional[Tensor]]] = None) -> List[Tensor]:
        return self.model(x=x, mask=mask)

    def _shared_step(self, batch, batch_idx, stage='train'):
        x, y = batch
        y_hat: List[torch.Tensor] = self.model(x=x, mask=None)
        loss = self.combined_loss(y_hat, y)

        with torch.no_grad():
            y_hat_metrics, y_true_metrics = self.y_shape_adjust(y_hat, y)
            if stage == 'train':
                self.train_metrics(y_hat_metrics, y_true_metrics)
                self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True)
                self.log_dict(self.train_metrics, prog_bar=True, on_step=False, on_epoch=True)
                for i, (y_hat_i, y_i) in enumerate(zip(y_hat, y)):
                    self.individual_metrics_train[str(i)](y_hat_i, y_i)
                    self.log_dict(self.individual_metrics_train[str(i)], prog_bar=False, on_step=False, on_epoch=True)
            if stage == 'valid':
                self.valid_metrics(y_hat_metrics, y_true_metrics)
                self.log("valid_loss", loss, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)
                self.log_dict(self.valid_metrics, prog_bar=False, on_step=False, on_epoch=True)
                for i, (y_hat_i, y_i) in enumerate(zip(y_hat, y)):
                    self.individual_metrics_valid[str(i)](y_hat_i, y_i)
                    self.log_dict(self.individual_metrics_valid[str(i)], prog_bar=False, on_step=False, on_epoch=True)
        return loss

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, batch_idx, stage='train')

    def validation_step(self, batch, batch_idx):
        return self._shared_step(batch, batch_idx, stage='valid')

    def configure_optimizers(self):
        opti = optim.Adam(self.model.parameters(), lr=self.lr)
        scheduler = StepLR(opti, step_size=self.step_reduce, gamma=self.step_gamma)
        return [opti], [
            {
                'scheduler': scheduler,
                'interval': 'epoch',
            }
        ]
