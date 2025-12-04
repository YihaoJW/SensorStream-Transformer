from typing import List, Optional

import lightning as L
import torch
import torchmetrics
from torch import Tensor, optim
from torch.optim.lr_scheduler import StepLR

from ...Model.CogLoadEstimation import CogLoadEstimationModel


class CogLoadTrainingWrap(L.LightningModule):

    def __init__(self, model: CogLoadEstimationModel,
                 lr: float = 1e-5,
                 step_reduce=30,
                 step_gamma=0.1,
                 max_epoch=400,
                 **kwargs):
        super().__init__()
        self.model = model
        self.lr = lr
        self.step_reduce = step_reduce
        self.max_epoch = max_epoch
        self.step_gamma = step_gamma
        ## TODO check loss
        self.criterion = torch.nn.BCEWithLogitsLoss(reduction="mean")
        self.train_metrics = torchmetrics.MetricCollection(
            {
                "acc": torchmetrics.Accuracy(task="binary"),
                "au_roc": torchmetrics.AUROC(task="binary"),
            },
            prefix="train_",
        )
        self.valid_metrics = self.train_metrics.clone(prefix="valid_")

    def forward(self, x: List[Tensor], mask: Optional[List[Optional[Tensor]]] = None) -> List[Tensor]:
        return self.model(x=x, mask=mask)

    def _shared_step(self, batch, batch_idx, stage='train'):
        x, y = batch
        accelerometer, ppg, temp, eda, padding_mask = x
        label = y
        y_hat: List[torch.Tensor] = self.model(x=[accelerometer, ppg, temp, eda], mask=[padding_mask] * 4)
        loss = self.criterion(y_hat[0], label)

        with torch.no_grad():
            if stage == 'train':
                self.train_metrics(y_hat[0], label)
                self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True)
                self.log_dict(self.train_metrics, prog_bar=True, on_step=True, on_epoch=True)
            if stage == 'valid':
                self.valid_metrics(y_hat[0], label)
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
        # CosineAnnealingLR
        # scheduler = optim.lr_scheduler.CosineAnnealingLR(opti, T_max=self.max_epoch)
        return [opti], [
            {
                'scheduler': scheduler,
                'interval': 'epoch',
            }
        ]
