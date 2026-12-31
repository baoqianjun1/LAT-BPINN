"""Neural forward surrogate for parameter-conditioned 8-lead ECG signals.

The model maps ``(time, physical parameters) -> normalised ECG``. Input bounds
are registered as buffers, so training and Bayesian inference use exactly the
same transformation after loading a state dict.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn


class FourierTimeFeatures(nn.Module):
    """Fixed multi-scale features that help represent a sharp QRS complex."""

    def __init__(self, n_frequencies: int = 12):
        super().__init__()
        if n_frequencies < 1:
            raise ValueError("n_frequencies must be positive")
        # Log-spaced frequencies from 1 to 64 cover slow T-wave and
        # sharp QRS structure without exceeding the useful range of 450 points.
        frequencies = torch.logspace(
            0.0, 6.0, steps=n_frequencies, base=2.0, dtype=torch.float32
        )
        self.register_buffer("frequencies", frequencies)

    @property
    def output_dim(self) -> int:
        return 2 * int(self.frequencies.numel())

    def forward(self, t_normalised: torch.Tensor) -> torch.Tensor:
        phase = np.pi * t_normalised * self.frequencies.unsqueeze(0)
        return torch.cat((torch.sin(phase), torch.cos(phase)), dim=-1)


def get_activation(name: str) -> nn.Module:
    name = name.lower()
    if name == "tanh":
        return nn.Tanh()
    if name in {"silu", "swish"}:
        return nn.SiLU()
    if name == "gelu":
        return nn.GELU()
    if name == "relu":
        return nn.ReLU()
    raise ValueError(f"Unsupported activation: {name}")


class ResidualBlock(nn.Module):
    """Residual MLP block without batch statistics or stochastic dropout."""

    def __init__(self, in_dim: int, out_dim: int, activation: str):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, out_dim)
        self.fc2 = nn.Linear(out_dim, out_dim)
        self.skip = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()
        self.activation = get_activation(activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        x = self.activation(self.fc1(x))
        x = self.fc2(x)
        return self.activation(x + residual)


class ECG_PINN(nn.Module):
    """Parameter-conditioned ECG forward model.

    Despite the historical class name, ECG-only supervision cannot impose a
    reaction-Eikonal PDE correctly because spatial activation and voltage states
    are not outputs. This class is therefore a differentiable, physics-ready
    forward surrogate; physically generated paired data provide the key prior.
    """

    def __init__(
        self,
        n_parameters: int,
        hidden_layers: List[int],
        activation: str = "silu",
        n_leads: int = 8,
        dropout_rate: float = 0.0,
        use_residual: bool = True,
        n_fourier_frequencies: int = 12,
        enable_lat_head: bool = False,
        lat_hidden_layers: Optional[List[int]] = None,
        enable_shared_parameter_encoder: bool = False,
        include_raw_parameters_in_heads: bool = False,
        parameter_encoder_hidden_layers: Optional[List[int]] = None,
    ):
        super().__init__()
        if not hidden_layers:
            raise ValueError("hidden_layers cannot be empty")
        if dropout_rate != 0.0:
            raise ValueError(
                "dropout_rate must be 0 for deterministic Bayesian likelihood evaluation"
            )

        self.n_parameters = int(n_parameters)
        self.n_leads = int(n_leads)
        self.hidden_layers = list(hidden_layers)
        self.activation_name = activation
        self.use_residual = bool(use_residual)
        self.n_fourier_frequencies = int(n_fourier_frequencies)
        self.enable_lat_head = bool(enable_lat_head)
        self.lat_hidden_layers = list(lat_hidden_layers or hidden_layers[:2])
        self.enable_shared_parameter_encoder = bool(enable_shared_parameter_encoder)
        self.include_raw_parameters_in_heads = bool(include_raw_parameters_in_heads)
        self.parameter_encoder_hidden_layers = list(
            parameter_encoder_hidden_layers or [128, 64]
        )
        if self.enable_shared_parameter_encoder and not self.parameter_encoder_hidden_layers:
            raise ValueError("parameter_encoder_hidden_layers cannot be empty")
        if (
            self.include_raw_parameters_in_heads
            and not self.enable_shared_parameter_encoder
        ):
            raise ValueError(
                "include_raw_parameters_in_heads requires the shared parameter encoder"
            )

        self.register_buffer("parameter_low", torch.zeros(self.n_parameters))
        self.register_buffer("parameter_high", torch.ones(self.n_parameters))
        self.register_buffer("time_low", torch.tensor(0.0))
        self.register_buffer("time_high", torch.tensor(1.0))
        if self.enable_lat_head:
            self.register_buffer("xyz_low", torch.zeros(3))
            self.register_buffer("xyz_high", torch.ones(3))

        self.time_features = FourierTimeFeatures(self.n_fourier_frequencies)
        self.parameter_encoder = (
            self._build_parameter_encoder(activation)
            if self.enable_shared_parameter_encoder
            else None
        )
        parameter_feature_dim = (
            self.parameter_encoder_hidden_layers[-1]
            if self.enable_shared_parameter_encoder
            else self.n_parameters
        )
        if self.include_raw_parameters_in_heads:
            parameter_feature_dim += self.n_parameters
        input_dim = parameter_feature_dim + 1 + self.time_features.output_dim

        layers: List[nn.Module] = []
        previous_dim = input_dim
        for hidden_dim in self.hidden_layers:
            if self.use_residual:
                layers.append(ResidualBlock(previous_dim, hidden_dim, activation))
            else:
                layers.extend((nn.Linear(previous_dim, hidden_dim), get_activation(activation)))
            previous_dim = hidden_dim
        layers.append(nn.Linear(previous_dim, self.n_leads))
        self.network = nn.Sequential(*layers)
        self.lat_network = (
            self._build_lat_network(activation, parameter_feature_dim)
            if self.enable_lat_head
            else None
        )
        self.reset_parameters()

    def _build_parameter_encoder(self, activation: str) -> nn.Sequential:
        layers: List[nn.Module] = []
        previous_dim = self.n_parameters
        for hidden_dim in self.parameter_encoder_hidden_layers:
            if self.use_residual:
                layers.append(ResidualBlock(previous_dim, hidden_dim, activation))
            else:
                layers.extend(
                    (nn.Linear(previous_dim, hidden_dim), get_activation(activation))
                )
            previous_dim = hidden_dim
        return nn.Sequential(*layers)

    def _build_lat_network(
        self, activation: str, parameter_feature_dim: int
    ) -> nn.Sequential:
        layers: List[nn.Module] = []
        previous_dim = parameter_feature_dim + 3
        for hidden_dim in self.lat_hidden_layers:
            if self.use_residual:
                layers.append(ResidualBlock(previous_dim, hidden_dim, activation))
            else:
                layers.extend((nn.Linear(previous_dim, hidden_dim), get_activation(activation)))
            previous_dim = hidden_dim
        layers.append(nn.Linear(previous_dim, 1))
        return nn.Sequential(*layers)

    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def set_input_bounds(
        self,
        parameter_low: torch.Tensor,
        parameter_high: torch.Tensor,
        time_low: float,
        time_high: float,
    ) -> None:
        low = torch.as_tensor(parameter_low, dtype=self.parameter_low.dtype)
        high = torch.as_tensor(parameter_high, dtype=self.parameter_high.dtype)
        if low.shape != self.parameter_low.shape or high.shape != self.parameter_high.shape:
            raise ValueError("Parameter bounds have the wrong shape")
        if torch.any(high <= low) or time_high <= time_low:
            raise ValueError("Every upper input bound must exceed its lower bound")
        with torch.no_grad():
            self.parameter_low.copy_(low)
            self.parameter_high.copy_(high)
            self.time_low.fill_(float(time_low))
            self.time_high.fill_(float(time_high))

    def set_spatial_bounds(self, node_xyz: torch.Tensor) -> None:
        if not self.enable_lat_head:
            raise RuntimeError("Cannot set spatial bounds when the LAT head is disabled")
        xyz = torch.as_tensor(node_xyz, dtype=self.xyz_low.dtype)
        if xyz.ndim != 2 or xyz.shape[1] != 3:
            raise ValueError(f"Expected node_xyz [N, 3], got {tuple(xyz.shape)}")
        low = xyz.amin(dim=0)
        high = xyz.amax(dim=0)
        if torch.any(high <= low):
            raise ValueError("Every spatial upper bound must exceed its lower bound")
        with torch.no_grad():
            self.xyz_low.copy_(low)
            self.xyz_high.copy_(high)

    def normalize_inputs(
        self, t: torch.Tensor, parameters: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        parameter_scale = (self.parameter_high - self.parameter_low).clamp_min(1e-8)
        time_scale = (self.time_high - self.time_low).clamp_min(1e-8)
        p = 2.0 * (parameters - self.parameter_low) / parameter_scale - 1.0
        t_norm = 2.0 * (t - self.time_low) / time_scale - 1.0
        return t_norm, p

    def normalize_parameters(self, parameters: torch.Tensor) -> torch.Tensor:
        parameter_scale = (self.parameter_high - self.parameter_low).clamp_min(1e-8)
        return 2.0 * (parameters - self.parameter_low) / parameter_scale - 1.0

    def normalize_xyz(self, xyz: torch.Tensor) -> torch.Tensor:
        if not self.enable_lat_head:
            raise RuntimeError("Cannot normalise xyz when the LAT head is disabled")
        xyz_scale = (self.xyz_high - self.xyz_low).clamp_min(1e-8)
        return 2.0 * (xyz - self.xyz_low) / xyz_scale - 1.0

    def encode_parameters(self, parameters: torch.Tensor) -> torch.Tensor:
        """Return the parameter representation shared by ECG and LAT heads."""
        normalised = self.normalize_parameters(parameters)
        if self.parameter_encoder is None:
            return normalised
        encoded = self.parameter_encoder(normalised)
        if self.include_raw_parameters_in_heads:
            return torch.cat((normalised, encoded), dim=-1)
        return encoded

    def forward(self, t: torch.Tensor, parameters: torch.Tensor) -> torch.Tensor:
        if t.ndim == 1:
            t = t.unsqueeze(-1)
        if parameters.ndim == 1:
            parameters = parameters.unsqueeze(0)
        if t.ndim != 2 or t.shape[1] != 1:
            raise ValueError(f"Expected t shape [N, 1], got {tuple(t.shape)}")
        if parameters.ndim != 2 or parameters.shape[1] != self.n_parameters:
            raise ValueError(
                f"Expected parameters shape [N, {self.n_parameters}], "
                f"got {tuple(parameters.shape)}"
            )
        if t.shape[0] != parameters.shape[0]:
            raise ValueError("t and parameters must have the same first dimension")

        t_norm, _ = self.normalize_inputs(t, parameters)
        parameter_features = self.encode_parameters(parameters)
        features = torch.cat(
            (t_norm, self.time_features(t_norm), parameter_features), dim=-1
        )
        return self.network(features)

    def predict_waveform(
        self, parameters: torch.Tensor, time_grid: torch.Tensor
    ) -> torch.Tensor:
        """Return normalised ECG with shape ``[batch, time, leads]``."""
        if parameters.ndim == 1:
            parameters = parameters.unsqueeze(0)
        if time_grid.ndim != 1:
            raise ValueError("time_grid must be one-dimensional")
        batch_size, n_time = parameters.shape[0], time_grid.numel()
        expanded_parameters = (
            parameters[:, None, :]
            .expand(batch_size, n_time, self.n_parameters)
            .reshape(-1, self.n_parameters)
        )
        expanded_time = (
            time_grid[None, :, None]
            .expand(batch_size, n_time, 1)
            .reshape(-1, 1)
        )
        prediction = self.forward(expanded_time, expanded_parameters)
        return prediction.reshape(batch_size, n_time, self.n_leads)

    def predict_lat(self, parameters: torch.Tensor, xyz: torch.Tensor) -> torch.Tensor:
        """Return normalised LAT predictions with shape ``[batch, nodes]``."""
        if self.lat_network is None:
            raise RuntimeError("LAT head is disabled for this model")
        if parameters.ndim == 1:
            parameters = parameters.unsqueeze(0)
        if xyz.ndim == 2:
            xyz = xyz.unsqueeze(0).expand(parameters.shape[0], -1, -1)
        if xyz.ndim != 3 or xyz.shape[2] != 3:
            raise ValueError(f"Expected xyz [B, N, 3] or [N, 3], got {tuple(xyz.shape)}")
        if xyz.shape[0] != parameters.shape[0]:
            raise ValueError("xyz and parameters must have the same batch size")
        batch_size, n_nodes = xyz.shape[:2]
        parameter_features = self.encode_parameters(parameters)
        p_expanded = (
            parameter_features[:, None, :]
            .expand(batch_size, n_nodes, parameter_features.shape[1])
            .reshape(-1, parameter_features.shape[1])
        )
        xyz_norm = self.normalize_xyz(xyz.reshape(-1, 3))
        features = torch.cat((xyz_norm, p_expanded), dim=-1)
        return self.lat_network(features).reshape(batch_size, n_nodes)

    def forward_with_gradients(
        self, t: torch.Tensor, parameters: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        t = t.detach().clone().requires_grad_(True)
        ecg = self.forward(t, parameters)
        derivatives = []
        for lead in range(self.n_leads):
            derivative = torch.autograd.grad(
                ecg[:, lead].sum(),
                t,
                create_graph=True,
                retain_graph=True,
            )[0]
            derivatives.append(derivative)
        return {"ecg": ecg, "d_ecg_dt": torch.cat(derivatives, dim=1)}

    def model_config(self) -> dict:
        return {
            "n_parameters": self.n_parameters,
            "hidden_layers": self.hidden_layers,
            "activation": self.activation_name,
            "n_leads": self.n_leads,
            "dropout_rate": 0.0,
            "use_residual": self.use_residual,
            "n_fourier_frequencies": self.n_fourier_frequencies,
            "enable_lat_head": self.enable_lat_head,
            "lat_hidden_layers": self.lat_hidden_layers,
            "enable_shared_parameter_encoder": self.enable_shared_parameter_encoder,
            "include_raw_parameters_in_heads": self.include_raw_parameters_in_heads,
            "parameter_encoder_hidden_layers": self.parameter_encoder_hidden_layers,
        }


def farthest_point_indices(xyz: torch.Tensor, count: int) -> torch.Tensor:
    """Choose reproducible anchors from geometry alone, without LAT labels."""
    points = torch.as_tensor(xyz, dtype=torch.float32, device="cpu")
    if points.ndim != 2 or points.shape[1] != 3 or count < 1 or count > len(points):
        raise ValueError("Expected [N, 3] geometry with 1 <= count <= N")
    scale = (points.amax(0) - points.amin(0)).clamp_min(1e-8)
    points = (points - points.amin(0)) / scale
    centroid = points.mean(0)
    chosen = torch.empty(count, dtype=torch.long)
    chosen[0] = (points - centroid).square().sum(1).argmin()
    nearest = (points - points[chosen[0]]).square().sum(1)
    for position in range(1, count):
        chosen[position] = nearest.argmax()
        distance = (points - points[chosen[position]]).square().sum(1)
        nearest = torch.minimum(nearest, distance)
    return chosen


class SparseLATGuidedECG(ECG_PINN):
    """ECG and LAT heads with a 24-anchor LAT-to-ECG conditioning pathway."""

    def __init__(self, *args, anchor_count: int = 24,
                 anchor_feature_dim: int = 32, **kwargs):
        if not kwargs.get("enable_lat_head", False):
            raise ValueError("Sparse LAT conditioning requires the LAT head")
        if not kwargs.get("use_residual", True):
            raise ValueError("LAT conditioning requires residual blocks")
        super().__init__(*args, **kwargs)
        if anchor_count < 1 or anchor_feature_dim < 1:
            raise ValueError("Anchor count and feature dimension must be positive")
        self.anchor_count = int(anchor_count)
        self.anchor_feature_dim = int(anchor_feature_dim)
        self.register_buffer("anchor_indices", torch.full((anchor_count,), -1, dtype=torch.long))
        self.register_buffer("anchor_xyz", torch.zeros(anchor_count, 3))
        self.anchor_encoder = nn.Sequential(
            nn.Linear(anchor_count, anchor_feature_dim),
            nn.SiLU(),
            nn.Linear(anchor_feature_dim, anchor_feature_dim),
            nn.SiLU(),
        )
        parameter_dim = (
            self.parameter_encoder_hidden_layers[-1]
            if self.enable_shared_parameter_encoder else self.n_parameters
        )
        if self.include_raw_parameters_in_heads:
            parameter_dim += self.n_parameters
        ecg_input_dim = parameter_dim + 1 + self.time_features.output_dim
        self.network[0] = ResidualBlock(
            ecg_input_dim + anchor_feature_dim,
            self.hidden_layers[0], self.activation_name,
        )
        self.reset_parameters()

    def set_spatial_bounds(self, node_xyz: torch.Tensor) -> None:
        super().set_spatial_bounds(node_xyz)
        xyz = torch.as_tensor(node_xyz, dtype=self.anchor_xyz.dtype, device="cpu")
        chosen = farthest_point_indices(xyz, self.anchor_count)
        with torch.no_grad():
            self.anchor_indices.copy_(chosen.to(self.anchor_indices.device))
            self.anchor_xyz.copy_(xyz[chosen].to(self.anchor_xyz.device))

    def _anchor_features(self, parameters: torch.Tensor) -> torch.Tensor:
        if torch.any(self.anchor_indices < 0):
            raise RuntimeError("Call set_spatial_bounds before ECG prediction")
        anchor_lat = self.predict_lat(parameters, self.anchor_xyz)
        return self.anchor_encoder(anchor_lat)

    def forward(self, t: torch.Tensor, parameters: torch.Tensor) -> torch.Tensor:
        if t.ndim == 1:
            t = t.unsqueeze(-1)
        if parameters.ndim == 1:
            parameters = parameters.unsqueeze(0)
        if t.ndim != 2 or t.shape[1] != 1 or parameters.ndim != 2:
            raise ValueError("Expected time [N,1] and parameters [N,P]")
        if len(t) != len(parameters) or parameters.shape[1] != self.n_parameters:
            raise ValueError("Mismatched time and parameter rows")
        t_norm, _ = self.normalize_inputs(t, parameters)
        features = torch.cat((
            t_norm, self.time_features(t_norm),
            self.encode_parameters(parameters), self._anchor_features(parameters),
        ), dim=-1)
        return self.network(features)

    def predict_waveform(
        self, parameters: torch.Tensor, time_grid: torch.Tensor
    ) -> torch.Tensor:
        """Compute anchor LAT once per parameter set, not once per time point."""
        if parameters.ndim == 1:
            parameters = parameters.unsqueeze(0)
        if time_grid.ndim != 1 or parameters.ndim != 2:
            raise ValueError("Expected time grid [T] and parameters [B,P]")
        batch_size, n_time = parameters.shape[0], time_grid.numel()
        t = time_grid.reshape(-1, 1)
        time_normalized, _ = self.normalize_inputs(
            t, parameters[:1].expand(n_time, -1)
        )
        time_features = torch.cat((
            time_normalized, self.time_features(time_normalized)
        ), dim=-1)
        parameters_encoded = self.encode_parameters(parameters)
        anchors_encoded = self._anchor_features(parameters)
        features = torch.cat((
            time_features.unsqueeze(0).expand(batch_size, -1, -1),
            parameters_encoded.unsqueeze(1).expand(-1, n_time, -1),
            anchors_encoded.unsqueeze(1).expand(-1, n_time, -1),
        ), dim=-1)
        return self.network(features.reshape(batch_size * n_time, -1)).reshape(
            batch_size, n_time, self.n_leads
        )

    def model_config(self) -> dict:
        config = super().model_config()
        config.update(anchor_count=self.anchor_count,
                      anchor_feature_dim=self.anchor_feature_dim)
        return config


class NormalizedResidualLAT(SparseLATGuidedECG):

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.lat_feature_norm = nn.LayerNorm(self.anchor_feature_dim)
        self.parameter_residual = nn.Sequential(nn.Linear(self.n_parameters, 32), nn.SiLU(), nn.Linear(32, self.anchor_feature_dim))
        self.fusion_scale = nn.Parameter(torch.tensor(0.1))

    def _anchor_features(self, p):
        return self.lat_feature_norm(super()._anchor_features(p)) + torch.tanh(self.fusion_scale) * self.parameter_residual(self.normalize_parameters(p))
