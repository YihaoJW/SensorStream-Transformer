import torch
from torchmetrics.aggregation import MeanMetric


class VoltageRMSE(MeanMetric):
    def update(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        rmse = self.calculate_rmse(preds, targets)
        return super().update(rmse)

    @staticmethod
    def calculate_rmse(y_pred: torch.Tensor, y_true: torch.Tensor):
        # y_pred, y_true has shape (B,T,C,2)
        y_diff = y_pred - y_true
        mag_error: torch.Tensor = (y_diff ** 2).sum(dim=-1)
        mag_y_true: torch.Tensor = (y_true ** 2).sum(dim=-1)
        # mag_error / mag_y_true. if mag_true is 0 result is 0
        ratio = torch.where(mag_y_true == 0,
                            torch.zeros_like(mag_error),
                            mag_error / mag_y_true)
        # sum over C
        ratio = ratio.mean(dim=-1)
        return torch.sqrt(ratio)


class VoltagePAE(MeanMetric):
    def update(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        rmse = self.calculate_pae(preds, targets)
        return super().update(rmse)

    @staticmethod
    def calculate_pae(y_pred: torch.Tensor, y_true: torch.Tensor):
        # y_pred, y_true has shape (B,T,C,2)
        # Calculate Phase Angle for y_pred and y_true
        angle_pred = torch.atan2(y_pred[..., 1], y_pred[..., 0])
        angle_true = torch.atan2(y_true[..., 1], y_true[..., 0])
        # Calculate the difference in phase angle
        angle_diff = angle_pred - angle_true
        angle_diff = (angle_diff + torch.pi) % (2 * torch.pi) - torch.pi

        mag_true = torch.sqrt((y_true[..., 0] ** 2) + (y_true[..., 1] ** 2))
        small_mask = (mag_true < 1e-4)  # shape = (B, T, C)
        angle_diff = torch.where(small_mask, torch.zeros_like(angle_diff), angle_diff)
        # abs
        angle_diff = torch.abs(angle_diff).mean(dim=-1)
        return angle_diff
