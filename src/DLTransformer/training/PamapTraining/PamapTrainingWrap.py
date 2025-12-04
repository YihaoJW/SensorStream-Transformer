from typing import List, Optional

import lightning as L
import torch
import torchmetrics
from torch import Tensor, optim
from torch.optim.lr_scheduler import StepLR

from ...Model.DSSEEstimation import DSSEEstimationModel


class PamapTrainingWrap(L.LightningModule):

    def __init__(self, model: DSSEEstimationModel,
                 lr: float = 1e-5,
                 step_reduce=30,
                 step_gamma=0.1,
                 num_classes: int = 18,  # Default for PAMAP2 dataset
                 **kwargs):
        super().__init__()
        self.model = model
        self.lr = lr
        self.step_reduce = step_reduce
        self.step_gamma = step_gamma
        self.num_classes = num_classes
        self.criterion = torch.nn.CrossEntropyLoss(reduction="mean")

        # Define metrics for a classification task
        self.train_metrics: torchmetrics.MetricCollection = torchmetrics.MetricCollection(
            {
                "accuracy": torchmetrics.Accuracy(task="multiclass", num_classes=num_classes, average="macro"),
                "top2": torchmetrics.Accuracy(task="multiclass", num_classes=num_classes, top_k=2, average="macro"),
                "auroc": torchmetrics.AUROC(task="multiclass", num_classes=num_classes, average="macro"),
                "f1": torchmetrics.F1Score(task="multiclass", num_classes=num_classes, average="macro"),
            },
            prefix="train_last_",
        )
        self.valid_metrics: torchmetrics.MetricCollection = self.train_metrics.clone(prefix="valid_last_")
        self.train_metrics_full: torchmetrics.MetricCollection = self.train_metrics.clone(prefix="train_full_")
        self.valid_metrics_full: torchmetrics.MetricCollection = self.train_metrics.clone(prefix="valid_full_")

    def forward(self, x: List[Tensor], mask: Optional[List[Optional[Tensor]]] = None) -> List[Tensor]:
        return self.model(x=x, mask=mask)

    def _shared_step(self, batch, batch_idx, stage='train'):
        x, y = batch
        # Model output will be a list of tensors, where y_hat[0] contains the predictions
        y_hat: List[torch.Tensor] = self.model(x=x, mask=None)

        # Extract activity_id from y
        # y[0] has shape [batch_size, lag, 1, 1]
        y_true = y[0].squeeze(-1).squeeze(-1).long()  # Convert to [batch_size, lag]

        # Ensure y_hat[0] has shape [batch_size, lag, class_num, 1]
        # and squeeze it to [batch_size, lag, class_num]
        y_pred_raw = y_hat[0].squeeze(-1)  # Convert to [batch_size, lag, num_classes]

        # Transpose for CrossEntropyLoss: [batch_size, num_classes, lag]
        # CrossEntropyLoss accepts (minibatch, C, d_1, d_2, ..., d_K)
        y_pred_transposed = y_pred_raw.transpose(1, 2)  # [batch_size, num_classes, lag]

        # No need to reshape - CrossEntropyLoss can handle multi-dimensional inputs
        loss = self.criterion(y_pred_transposed, y_true)

        # For metrics evaluation, only use the last time step (same as DSSETrainingWrap)
        # Extract only the last time step for evaluation
        y_pred_eval = y_pred_transposed[:, :, -1:].contiguous()  # [batch_size, num_classes, 1]
        y_true_eval = y_true[:, -1:].contiguous()  # [batch_size, 1]

        with torch.no_grad():
            if stage == 'train':
                self.train_metrics(y_pred_eval, y_true_eval)
                self.train_metrics_full(y_pred_transposed, y_true)
                self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True)
                self.log_dict(self.train_metrics, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True)
                self.log_dict(self.train_metrics_full, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True)
            if stage == 'valid':
                self.valid_metrics_full(y_pred_transposed, y_true)
                self.valid_metrics(y_pred_eval, y_true_eval)
                self.log("valid_loss", loss, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)
                self.log_dict(self.valid_metrics, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)
                self.log_dict(self.valid_metrics_full, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)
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
