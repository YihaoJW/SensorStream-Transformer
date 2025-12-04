from typing import List, TypedDict, Tuple, Optional

import lightning as L
import torch
import torchmetrics
from torch import nn, Tensor, optim
from torch.nn import functional as F
from torch.optim.lr_scheduler import StepLR

from DLTransformer.Model import AdvancedEmbeddingLayer, Decoder


class CroSSLModel(nn.Module):
    """
    CroSSL Model
    """

    class CroSSLModelConfig(TypedDict, total=True):
        """
        Typed Dict for Estimation Model config input
        """
        x_embeds: List[AdvancedEmbeddingLayer.AdvancedEmbeddingLayerConfig]
        decoder_config: Decoder.DecoderConfig
        num_combined: int
        output_dim: int

    def __init__(self,
                 decoder_config: Decoder.DecoderConfig,
                 x_embeds: List[AdvancedEmbeddingLayer.AdvancedEmbeddingLayerConfig],
                 num_combined: int,
                 output_dim: int,
                 mask_rate: float = 0.15,
                 max_length=4096,
                 **kwargs) -> None:
        super().__init__()
        self.embed_x_layers = nn.ModuleList([AdvancedEmbeddingLayer.from_config(**x_embed) for x_embed in x_embeds])
        self.num_combined = num_combined
        self.output_dim = output_dim
        self.max_length = max_length
        self.mask_rate = mask_rate
        self.sequential = nn.Sequential(
            nn.Linear(len(x_embeds) * x_embeds[0]['feature_embed_dim'] * max_length, decoder_config["embed_dim"]),
            nn.ReLU(),
            nn.Linear(decoder_config["embed_dim"], decoder_config["embed_dim"]),
            nn.ReLU(),
            nn.Linear(decoder_config["embed_dim"], decoder_config["embed_dim"]),
            nn.LayerNorm(decoder_config["embed_dim"])
        )
        self.predictor = nn.Sequential(
            nn.Linear(decoder_config["embed_dim"], 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, output_dim)
        )

    def input_processing(self, x: List[Tensor], mask: List[Tensor] = None) -> Tensor:
        x_l = [embed_layer(x_i) for embed_layer, x_i in zip(self.embed_x_layers, x)]
        x = torch.cat(x_l, dim=-1)
        B, T, C = x.shape
        L = self.max_length
        if T > L:
            x = x[:, :L, :]
        elif T < L:
            pad_len = L - T
            x = F.pad(x, (0, 0, 0, pad_len), value=0.0)
        x = x.flatten(start_dim=1)
        return x

    def get_emb(self, x: List[Tensor], mask: List[Tensor] = None) -> Tensor:
        x = self.input_processing(x, mask=mask)
        return self.sequential(x)

    def forward(self, x: List[Tensor], mask: List[Tensor] = None) -> Tensor:
        x = self.get_emb(x, mask=mask)
        x = self.predictor(x)
        return x

    def masked_pair_embedding(self, x: List[Tensor], mask: List[Tensor] = None) -> Tuple[Tensor, Tensor]:
        x = self.input_processing(x, mask=mask)
        # random mask x_1 and x_2 differently
        x_1_m = self.masking(x)
        x_2_m = self.masking(x)
        emb_1 = self.sequential(x_1_m)
        emb_2 = self.sequential(x_2_m)
        return emb_1, emb_2

    def prediction_from_embedding(self, x: Tensor) -> Tensor:
        x = self.predictor(x)
        return x

    def masking(self, x: Tensor) -> Tensor:
        # Create a random mask with probability self.mask_rate
        mask = torch.rand_like(x) < self.mask_rate
        # Apply the mask by setting masked positions to zero
        masked_x = x.clone()
        masked_x[mask] = 0.0
        return masked_x


class CroSSLTraining(L.LightningModule):

    def __init__(self, model: CroSSLModel,
                 lr: float = 1e-5,
                 step_reduce=190,
                 step_gamma=0.1,
                 max_epoch=400,
                 **kwargs):
        super().__init__()
        self.model = model
        self.lr = lr
        self.step_reduce = step_reduce
        self.max_epoch = max_epoch
        self.step_gamma = step_gamma

        self.weight_invariance = 25.0  # w_inv
        self.weight_variance = 25.0  # w_var
        self.weight_covariance = 1.0  # w_cov
        # variance threshold
        self.var_std_threshold = 1.0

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

    @staticmethod
    def variance_loss(z: Tensor, std_threshold: float, eps: float = 1e-4) -> Tensor:
        """
        z: (B, D)
        returns scalar variance loss for a single view
        """
        std = torch.sqrt(z.var(dim=0, unbiased=False) + eps)  # (D,)
        return torch.relu(std_threshold - std).mean()

    @staticmethod
    def covariance_loss(z: Tensor) -> Tensor:
        """
        z: (B, D)
        returns scalar covariance loss for a single view
        """
        batch_size, dim = z.shape
        z = z - z.mean(dim=0, keepdim=True)  # center
        cov = (z.T @ z) / (batch_size - 1)  # (D x D)
        cov_diag = torch.diag(torch.diag(cov))  # keep diagonal
        off_diag = cov - cov_diag  # zero diagonal elements
        return (off_diag.pow(2).sum()) / dim  # normalize by D

    def ssl_loss(
            self,
            emb1: Tensor,
            emb2: Tensor,
    ) -> Tensor:
        # shapes must match
        assert emb1.shape == emb2.shape, "emb1 and emb2 must have same shape"
        batch_size, dim = emb1.shape

        # 1. invariance term (mean‑squared error)
        invariance_term = F.mse_loss(emb1, emb2)
        # 2. variance term (average over two views)
        variance_term = 0.5 * (
                self.variance_loss(emb1, self.var_std_threshold) +
                self.variance_loss(emb2, self.var_std_threshold)
        )
        # 3. covariance term (average over two views)
        covariance_term = 0.5 * (
                self.covariance_loss(emb1) +
                self.covariance_loss(emb2)
        )
        # 4. weighted sum
        total_loss = (
                self.weight_invariance * invariance_term +
                self.weight_variance * variance_term +
                self.weight_covariance * covariance_term
        )
        return total_loss

    def training_step(self, batch, batch_idx):
        x, y = batch
        accelerometer, ppg, temp, eda, padding_mask = x
        label = y
        emb1, emb2 = self.model.masked_pair_embedding(x=[accelerometer, ppg, temp, eda], mask=[padding_mask] * 4)
        y_hat1 = self.model.prediction_from_embedding(emb1.detach())
        y_hat2 = self.model.prediction_from_embedding(emb2.detach())
        loss_class = (self.criterion(y_hat1, label) + self.criterion(y_hat2, label)) / 2
        loss_ssl = self.ssl_loss(emb1, emb2)
        loss = loss_class + loss_ssl
        with torch.no_grad():
            self.train_metrics(y_hat1, label)
            self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True)
            self.log_dict(self.train_metrics, prog_bar=True, on_step=True, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        accelerometer, ppg, temp, eda, padding_mask = x
        label = y
        y_hat = self.model.forward(x=[accelerometer, ppg, temp, eda], mask=[padding_mask] * 4)
        loss = self.criterion(y_hat, label)

        with torch.no_grad():
            self.valid_metrics(y_hat, label)
            self.log("valid_loss", loss, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)
            self.log_dict(self.valid_metrics, prog_bar=True, on_step=False, on_epoch=True)
        return loss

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
