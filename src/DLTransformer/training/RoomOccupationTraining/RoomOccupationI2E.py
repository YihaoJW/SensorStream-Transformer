from typing import List, Optional, Tuple

import lightning as L
import torch
import torchmetrics
from torch import Tensor, optim
from torch.nn import ModuleDict
from torch.optim.lr_scheduler import StepLR
from torchmetrics import MetricCollection

from .RoomOccupationMetrics import ExceptionMAE
from .UncertaintyWeighted import UncertainMSE, UncertainCCE
from ...Model.DSSEEstimation import DSSEEstimationI2E


class TrainingWrap(L.LightningModule):

    def __init__(self, model: DSSEEstimationI2E,
                 lr: float = 1e-5,
                 step_reduce=30,
                 step_gamma=0.1,
                 **kwargs):
        super().__init__()
        self.model = model
        self.lr = lr
        self.step_reduce = step_reduce
        self.step_gamma = step_gamma
        self.criterion = UncertainMSE(count=len(model.output_layers) - 1, weight_constrain=3)
        self.criterion_cata = UncertainCCE(count=1, weight_constrain=3)
        self.criterion_cata_mse = UncertainMSE(count=1, weight_constrain=3)

        self.train_metrics = torchmetrics.MetricCollection(
            {
                "mae": torchmetrics.MeanAbsoluteError(),
            },
            prefix="train_",
        )
        self.valid_metrics = self.train_metrics.clone(prefix="valid_")

        self.train_metrics_acc = torchmetrics.MetricCollection(
            {
                "acc": torchmetrics.Accuracy(task="multiclass", num_classes=8),
                "acc_2": torchmetrics.Accuracy(top_k=2, task="multiclass", num_classes=8),
                "acc_3": torchmetrics.Accuracy(top_k=3, task="multiclass", num_classes=8),
                "exp_mae": ExceptionMAE(),
            },
            prefix="train_",
        )
        self.valid_metrics_acc = self.train_metrics_acc.clone(prefix="valid_")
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

    @staticmethod
    def y_shape_adjust_cata(y_hat, y):
        # adjust y_hat and y to allow loss and metrics calculation
        # logical same as combined_loss
        y_hat_val = y_hat.squeeze(-1)
        y_true = y.squeeze([-1, -2])  # shape [batch_size, T]
        y_hat_val_p = y_hat_val.permute(0, 2, 1)  # shape [batch_size, num_classes, T]
        return y_hat_val_p, y_true

    def combined_loss(self, y_hat: List[Tensor], y: List[Tensor]) -> Tensor:
        return self.criterion(input=y_hat, target=y)

    def combined_loss_cata(self, y_hat: List[Tensor], y: List[Tensor]) -> Tensor:
        y_hat_val = y_hat[0].squeeze(-1)  # shape [batch_size, T, num_classes]
        y_true = y[0].squeeze([-1, -2])  # shape [batch_size, T]
        # Swap axes to [batch_size, num_classes, T]
        y_hat_val_p = y_hat_val.permute(0, 2, 1)  # shape [batch_size, num_classes, T]

        ce_loss = self.criterion_cata([y_hat_val_p], [y_true])
        # expected value calculation of expected number from prob
        y_hat_expected_prob = torch.softmax(y_hat_val, dim=-1)
        y_hat_expected = torch.sum(
            y_hat_expected_prob * torch.arange(y_hat_expected_prob.shape[-1]).type(torch.float).to(
                y_hat_expected_prob.device), dim=-1)  # shape [batch_size, T]
        # MSE of expected value
        mse_loss = self.criterion_cata_mse([y_hat_expected], [y_true.float()])
        return ce_loss + 0.05 * mse_loss

    def forward(self, x: List[Tensor], mask: Optional[List[Optional[Tensor]]] = None) -> List[Tensor]:
        return self.model(x=x, mask=mask)

    def _shared_step(self, batch, batch_idx, stage='train'):
        x, y = batch
        y_hat: List[torch.Tensor] = self.model(x=x, mask=None)
        y_hat_imp = y_hat[:-1]
        y_hat_acc = y_hat[-1:]
        y_imp = y[:-1]
        y_acc = y[-1:]

        loss = self.combined_loss(y_hat_imp, y_imp)
        loss_cata = self.combined_loss_cata(y_hat_acc, y_acc)

        with torch.no_grad():
            y_hat_metrics, y_true_metrics = self.y_shape_adjust(y_hat_imp, y_imp)
            y_hat_cata_metrics, y_true_cata_metrics = self.y_shape_adjust_cata(y_hat_acc[0], y_acc[0])
            if stage == 'train':
                self.train_metrics(y_hat_metrics, y_true_metrics)
                self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True)
                self.log_dict(self.train_metrics, prog_bar=True, on_step=False, on_epoch=True)
                for i, (y_hat_i, y_i) in enumerate(zip(y_hat_imp, y_imp)):
                    self.individual_metrics_train[str(i)](y_hat_i, y_i)
                    self.log_dict(self.individual_metrics_train[str(i)], prog_bar=False, on_step=False, on_epoch=True)
                self.train_metrics_acc(y_hat_cata_metrics, y_true_cata_metrics)
                self.log_dict(self.train_metrics_acc, prog_bar=False, on_step=False, on_epoch=True)
            if stage == 'valid':
                self.valid_metrics(y_hat_metrics, y_true_metrics)
                self.log("valid_loss", loss, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)
                self.log_dict(self.valid_metrics, prog_bar=False, on_step=False, on_epoch=True)
                for i, (y_hat_i, y_i) in enumerate(zip(y_hat_imp, y_imp)):
                    self.individual_metrics_valid[str(i)](y_hat_i, y_i)
                    self.log_dict(self.individual_metrics_valid[str(i)], prog_bar=False, on_step=False, on_epoch=True)
                self.valid_metrics_acc(y_hat_cata_metrics, y_true_cata_metrics)
                self.log_dict(self.valid_metrics_acc, prog_bar=False, on_step=False, on_epoch=True)
        return loss + loss_cata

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
