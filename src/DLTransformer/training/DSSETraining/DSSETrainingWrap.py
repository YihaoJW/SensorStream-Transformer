from typing import List, Optional

import lightning as L
import torch
import torchmetrics
from torch import Tensor, optim
from torch.optim.lr_scheduler import StepLR

from .DSSEMetrics import VoltageRMSE, VoltagePAE
from ...Model.DSSEEstimation import DSSEEstimationModel


class DSSETrainingWrap(L.LightningModule):

    def __init__(self, model: DSSEEstimationModel,
                 lr: float = 1e-5,
                 step_reduce=30,
                 step_gamma=0.1,
                 **kwargs):
        super().__init__()
        self.model = model
        self.lr = lr
        self.step_reduce = step_reduce
        self.step_gamma = step_gamma
        self.criterion = torch.nn.MSELoss(reduction="mean")
        self.train_metrics: torchmetrics.MetricCollection = torchmetrics.MetricCollection(
            {
                "mae": torchmetrics.MeanAbsoluteError(),
                "rmse": VoltageRMSE(),
                "pae": VoltagePAE(),
            },
            prefix="train_",
        )
        self.valid_metrics: torchmetrics.MetricCollection = self.train_metrics.clone(prefix="valid_")

    def forward(self, x: List[Tensor], mask: Optional[List[Optional[Tensor]]] = None) -> List[Tensor]:
        return self.model(x=x, mask=mask)

    def _shared_step(self, batch, batch_idx, stage='train'):
        x, y = batch
        y_hat: List[torch.Tensor] = self.model(x=x, mask=None)
        loss = self.criterion(y_hat[0], y[0])
        # Y Shape [batch_size, T, num_classes, 2]
        # Validation only on the last time step
        y_hat_eval = y_hat[0][:, -1:].contiguous()
        y_true_eval = y[0][:, -1:].contiguous()

        with torch.no_grad():
            if stage == 'train':
                self.train_metrics(y_hat_eval, y_true_eval)
                self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True)
                self.log_dict(self.train_metrics, prog_bar=True, on_step=True, on_epoch=True)
            if stage == 'valid':
                self.valid_metrics(y_hat_eval, y_true_eval)
                self.log("valid_loss", loss, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)
                self.log_dict(self.valid_metrics, prog_bar=True, on_step=False, on_epoch=True)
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
