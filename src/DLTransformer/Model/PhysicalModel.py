from typing import List, TypedDict, Tuple

import numpy as np
import torch
import torch.nn as nn


class BNN(nn.Module):
    """
    BNN Calibration Layer no learnable parameters Map Voltage to Power Flow

    # S1 = (yu yu.T + yw yw.T) * WG + (yw yu.T - yu yw.T) * WB
    # S2 = (yw yu.T - yu yw.T) * WG - (yu yu.T + yw yw.T) * WB
    # yp = S1 1.T
    # yq = S2 1.T
    yp is the real power flow yq is the reactive power flow
    yu is real part of admittance matrix yw is imaginary part of admittance matrix
    """

    def __init__(self, wb, wg):
        # Init WG and WB as Buffers
        # WG has shape (C, C) WB has shape (C, C) and W is promised to be symmetric
        super().__init__()
        self.register_buffer('WG', wb)
        self.register_buffer('WB', wg)

    def forward(self, x):
        # X has Shape (B, T, 2*C) Separate C into Real and Imaginary by half
        yu, yw = torch.chunk(x, 2, dim=-1)
        # Calculate Power Flow
        yuu = torch.einsum("...i,...j->...ij", yu, yu)  # (B, T, C, C)
        yww = torch.einsum("...i,...j->...ij", yw, yw)
        ywu = torch.einsum("...i,...j->...ij", yw, yu)
        yuw = torch.einsum("...i,...j->...ij", yu, yw)
        add = yuu + yww  # (B, T, C, C)
        diff = ywu - yuw
        yp = torch.einsum("...ij,ij->...i", add, self.WG) + torch.einsum("...ij,ij->...i", diff, self.WB)  # (B, T, C)
        yq = torch.einsum("...ij,ij->...i", diff, self.WG) - torch.einsum("...ij,ij->...i", add, self.WB)  # (B, T, C)
        return torch.stack([yp, yq], dim=-1)  # (B, T, C, 2)


class PhysicalEstimator(nn.Module):
    class PhysicalEstimatorConfig(TypedDict, total=True):
        y_bus_matrix: np.ndarray  # Complex Y Bus Matrix
        full_set_idx: List[str]  # Full Set of Index from csv, name must be unique
        power_obs_idx: List[str]  # Power Observation Index from csv
        voltage_mag_obs_idx: List[str]  # Voltage Magnitude Observation Index from csv
        voltage_ang_obs_idx: List[str]  # Voltage Angle Observation Index from csv
        voltage_pu_ref: np.ndarray  # Voltage PU Reference

    def __init__(self, y_bus_matrix: np.ndarray,
                 full_set_idx: List[str],
                 power_obs_idx: List[str],
                 voltage_mag_obs_idx: List[str],
                 voltage_ang_obs_idx: List[str],
                 voltage_pu_ref: np.ndarray):
        super().__init__()
        # selection
        select_list_power = [full_set_idx.index(i) for i in power_obs_idx if i in full_set_idx]
        select_list_voltage_mag = [full_set_idx.index(i) for i in voltage_mag_obs_idx if i in full_set_idx]
        select_list_voltage_ang = [full_set_idx.index(i) for i in voltage_ang_obs_idx if i in full_set_idx]
        # y_bus_pruned = y_bus_matrix[select_list_power] # shape[pruned_C, full_C]
        y_bus_pruned = y_bus_matrix
        # register as non-trainable parameter y_bus is complex
        self.register_buffer('y_bus', torch.tensor(y_bus_pruned, dtype=torch.complex128))
        # register voltage index
        self.register_buffer('voltage_mag_idx', torch.tensor(select_list_voltage_mag, dtype=torch.long))
        # register power index
        self.register_buffer('power_idx', torch.tensor(select_list_power, dtype=torch.long))
        # register angle index
        self.register_buffer('voltage_ang_idx', torch.tensor(select_list_voltage_ang, dtype=torch.long))
        # register voltage pu ref
        self.register_buffer('voltage_pu_ref', torch.tensor(voltage_pu_ref, dtype=torch.float64))

    def forward(self, voltage: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # voltage has shape (B, T, 2*C) convert to complex number
        voltage_real, voltage_imag = torch.chunk(voltage, 2, dim=-1)
        voltage_complex = torch.complex(voltage_real, voltage_imag).type(torch.complex128)

        # Reconstruction of Voltage, voltage is pu
        voltage_mag = voltage_complex[..., self.voltage_mag_idx].abs()
        voltage_ang = torch.angle(voltage_complex[..., self.voltage_ang_idx])
        voltage_estimated = torch.concat([voltage_mag, voltage_ang], dim=-1)

        voltage_complex = voltage_complex * self.voltage_pu_ref
        # cast to complex128
        # current_pruned = -torch.einsum("...c,pc->...p", voltage_complex, self.y_bus)
        # current_pruned = - torch.einsum("...c,pc->...p", voltage_complex, self.y_bus)[..., self.power_idx]
        current_pruned = -(voltage_complex @ self.y_bus)[..., self.power_idx]
        voltage_pruned = voltage_complex[..., self.power_idx]

        power_complex = voltage_pruned * torch.conj(current_pruned) / 1000
        # since power_complex is pu, but we need MW and MVar, we need to avoid float point underflow
        # power_complex = (power_complex * 10) * (self.voltage_pu_ref[self.power_idx] * 0.01) ** 2

        power_real = torch.real(power_complex)
        power_imag = torch.imag(power_complex)
        power_estimated = torch.concat([power_real, power_imag], dim=-1)

        return power_estimated.type(torch.float32), voltage_estimated.type(torch.float32)
