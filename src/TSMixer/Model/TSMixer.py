from typing import List, TypedDict, Optional

import lightning as L
import torch
import torchmetrics
from torch import nn, Tensor, optim
from torch.nn import functional as F
from torch.optim.lr_scheduler import StepLR

from DLTransformer.Model import AdvancedEmbeddingLayer, Decoder


class TimeMixing(nn.Module):
    """
    Time-mixing MLP shared across all features.
    Input: (B, L, C) - batch, look-back length, #features
    Output: (B, L, C) - same shape (residual)
    """

    def __init__(self, L, dropout=0.0):
        super().__init__()
        self.linear = nn.Linear(L, L)  # shared weight
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(L)

    def forward(self, x):
        x = x.transpose(1, 2)  # (B, C, L)
        y = self.linear(x)  # apply on time axis
        y = F.gelu(y)
        y = self.dropout(y)
        z = self.norm((x + y)).transpose(1, 2)
        return z


class FeatureMixing(nn.Module):
    """
    Two-layer residual MLP shared across all time steps (B.3.1).
    Input & output shape: (B, L, C)
    """

    def __init__(self, C, hidden_dim=None, dropout=0.0):
        super().__init__()
        hidden_dim = hidden_dim or C * 2
        self.fc1 = nn.Linear(C, hidden_dim)  # W₂
        self.fc2 = nn.Linear(hidden_dim, C)  # W₃
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(C)

    def forward(self, x):
        y = self.fc1(x)
        y = F.gelu(y)
        y = self.dropout(y)
        y = self.fc2(y)
        y = self.dropout(y)
        z = self.norm(x + y)
        return z


class MixerLayer(nn.Module):
    """Mixer Layer Eq.8"""

    def __init__(self, L, C, hidden_dim=None, dropout=0.0):
        super().__init__()
        self.time_mix = TimeMixing(L, dropout)
        self.feature_mix = FeatureMixing(C, hidden_dim, dropout)

    def forward(self, x):
        x = self.time_mix(x)
        x = self.feature_mix(x)
        return x  # shape (B, L, C)


class TSMixerModel(nn.Module):
    """
    CroSSL Model
    """

    class TSMixerModelConfig(TypedDict, total=True):
        """
        Typed Dict for Estimation Model config input
        """
        x_embeds: List[AdvancedEmbeddingLayer.AdvancedEmbeddingLayerConfig]
        decoder_config: Decoder.DecoderConfig
        num_decoders: int
        num_combined: int
        output_dim: int

    def __init__(self,
                 decoder_config: Decoder.DecoderConfig,
                 x_embeds: List[AdvancedEmbeddingLayer.AdvancedEmbeddingLayerConfig],
                 num_decoders: int,
                 num_combined: int,
                 output_dim: int,
                 max_length=4096,
                 time_projection=512) -> None:
        super().__init__()
        self.embed_x_layers = nn.ModuleList([AdvancedEmbeddingLayer.from_config(**x_embed) for x_embed in x_embeds])
        self.time_projection = nn.Linear(max_length, time_projection)
        self.TSMixer_layers = nn.ModuleList(
            [MixerLayer(
                L=time_projection,
                C=decoder_config['embed_dim'] * len(x_embeds),
                dropout=decoder_config['dropout']
            ) for _ in range(num_decoders)])
        self.predictor = nn.Linear(time_projection * decoder_config['embed_dim'] * len(x_embeds), output_dim)
        self.max_length = max_length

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
        # project on L
        x = self.time_projection(x.transpose(1, 2)).transpose(1, 2)
        return x

    def forward(self, x: List[Tensor], mask: List[Tensor] = None) -> Tensor:
        x = self.input_processing(x, mask=mask)
        for layer in self.TSMixer_layers:
            x = layer.forward(x)
        x = x.flatten(start_dim=1)
        x = self.predictor(x)
        return x


class TSMixerTrainingWarp(L.LightningModule):

    def __init__(self, model: TSMixerModel,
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
        y_hat: Tensor = self.model.forward(x=[accelerometer, ppg, temp, eda], mask=[padding_mask] * 4)
        loss = self.criterion(y_hat, label)

        with torch.no_grad():
            if stage == 'train':
                self.train_metrics(y_hat, label)
                self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True)
                self.log_dict(self.train_metrics, prog_bar=True, on_step=True, on_epoch=True)
            if stage == 'valid':
                self.valid_metrics(y_hat, label)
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
