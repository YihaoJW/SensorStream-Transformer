import torch
from torchmetrics.aggregation import MeanMetric


class ExceptionMAE(MeanMetric):
    def update(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        mae = self.calculate_mae(preds, targets)
        # mean over batch and time
        return super().update(mae)

    @staticmethod
    def calculate_mae(y_pred: torch.Tensor, y_true: torch.Tensor):
        # y_pred has shape (B,C,T)
        # y_true has shape (B,T)
        # calculated expected value on y_pred (y_pred) is logits
        y_pred_log = torch.softmax(y_pred, dim=1)
        y_pred_expected = torch.sum(
            y_pred_log * torch.arange(y_pred_log.shape[1])[..., torch.newaxis].type(torch.float).to(y_pred_log.device),
            dim=1)
        # calculate MAE
        mae = torch.abs(y_pred_expected - y_true)
        return mae
