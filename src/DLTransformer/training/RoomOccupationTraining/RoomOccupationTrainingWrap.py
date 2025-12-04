from typing import List, Optional

import lightning as L
import torch
import torchmetrics
from torch import Tensor, optim
from torch.optim.lr_scheduler import StepLR

from .RoomOccupationMetrics import ExceptionMAE
from ...Model.DSSEEstimation import DSSEEstimationModel


class TrainingWrap(L.LightningModule):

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
        # self.criterion = torch.nn.MSELoss(reduction="mean")
        self.criterion = torch.nn.CrossEntropyLoss()
        self.train_metrics: torchmetrics.MetricCollection = torchmetrics.MetricCollection(
            {
                "acc": torchmetrics.Accuracy(task="multiclass", num_classes=8),
                "acc_2": torchmetrics.Accuracy(top_k=2, task="multiclass", num_classes=8),
                "acc_3": torchmetrics.Accuracy(top_k=3, task="multiclass", num_classes=8),
                "mae": ExceptionMAE(),
            },
            prefix="train_",
        )
        self.valid_metrics: torchmetrics.MetricCollection = self.train_metrics.clone(prefix="valid_")

    @staticmethod
    def y_shape_adjust(y_hat, y):
        # adjust y_hat and y to allow loss and metrics calculation
        # logical same as combined_loss
        y_hat_val = y_hat.squeeze(-1)
        y_true = y.squeeze([-1, -2])
        y_hat_val_p = y_hat_val.permute(0, 2, 1)
        return y_hat_val_p, y_true

    def combined_loss(self, y_hat: List[Tensor], y: List[Tensor]) -> Tensor:
        # Assume list contain only one element
        # y_hat is onehot encoded estimation of number of people in the room (logits)
        # y is the actual number of people in the room
        # CE loss
        # Y_hat[0] has shape [batch_size, T, num_classes, 1] need [batch_size, T, num_classes]
        # Y[0] has shape [batch_size, T, 1, 1] need [batch_size, T] (integers)
        y_hat_val = y_hat[0].squeeze(-1)  # shape [batch_size, T, num_classes]
        y_true = y[0].squeeze([-1, -2])  # shape [batch_size, T]
        # Swap axes to [batch_size, num_classes, T]
        y_hat_val_p = y_hat_val.permute(0, 2, 1)  # shape [batch_size, num_classes, T]

        ce_loss = self.criterion(y_hat_val_p, y_true)
        # expected value calculation of expected number from prob
        y_hat_expected_prob = torch.softmax(y_hat_val, dim=-1)
        y_hat_expected = torch.sum(
            y_hat_expected_prob * torch.arange(y_hat_expected_prob.shape[-1]).type(torch.float).to(
                y_hat_expected_prob.device), dim=-1)  # shape [batch_size, T]
        # MSE of expected value
        mse_loss = torch.nn.functional.mse_loss(y_hat_expected, y_true.float())
        return ce_loss + 0.05 * mse_loss

    def forward(self, x: List[Tensor], mask: Optional[List[Optional[Tensor]]] = None) -> List[Tensor]:
        return self.model(x=x, mask=mask)

    def _shared_step(self, batch, batch_idx, stage='train'):
        x, y = batch
        y_hat: List[torch.Tensor] = self.model(x=x, mask=None)
        loss = self.combined_loss(y_hat, y)
        with torch.no_grad():
            # last step for evaluation only

            y_hat_metrics, y_true_metrics = self.y_shape_adjust(y_hat[0][:, -1:].contiguous(),
                                                                y[0][:, -1:].contiguous())
            if stage == 'train':
                self.train_metrics(y_hat_metrics, y_true_metrics)
                self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True)
                self.log_dict(self.train_metrics, prog_bar=True, on_step=True, on_epoch=True)
            if stage == 'valid':
                self.valid_metrics(y_hat_metrics, y_true_metrics)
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
