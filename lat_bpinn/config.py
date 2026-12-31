"""Configuration for the ECG forward surrogate training pipeline."""

from dataclasses import dataclass, field
from typing import List


@dataclass
class PINNConfig:
    hidden_layers: List[int] = field(default_factory=lambda: [256, 256, 256, 256])
    activation: str = "silu"
    n_fourier_frequencies: int = 12

    learning_rate: float = 0.0002
    min_learning_rate: float = 1e-6
    epochs: int = 1500
    batch_size: int = 16
    patience: int = 180
    weight_decay: float = 1e-5
    validation_fraction: float = 0.15
    test_fraction: float = 0.15
    seed: int = 42
    gradient_clip_norm: float = 5.0
    use_amp: bool = False
    num_workers: int = 0

    lambda_data: float = 1.0
    lambda_gradient: float = 0.05
    lambda_correlation: float = 0.10
    lambda_qrs: float = 1.0
    lambda_qrs_gradient: float = 0.2
    lambda_qrs_shape: float = 0.3
    qrs_end_ms: float = 120.0
    lambda_t_wave: float = 0.5
    lambda_t_wave_gradient: float = 0.05
    lambda_t_wave_shape: float = 0.25
    lambda_t_wave_correlation: float = 0.15
    t_wave_start_ms: float = 150.0
    t_wave_end_ms: float = 380.0
    lambda_lat: float = 0.05
    lambda_eikonal: float = 0.01
    lambda_root_boundary: float = 0.05
    lat_sample_nodes: int = 512
    eikonal_sample_nodes: int = 192
    root_boundary_sample_nodes: int = 64
    eikonal_fibre_speed: float = 0.065
    eikonal_normal_speed: float = 0.048
    lat_hidden_layers: List[int] = field(default_factory=lambda: [256, 256])
    enable_shared_parameter_encoder: bool = False
    include_raw_parameters_in_heads: bool = False
    parameter_encoder_hidden_layers: List[int] = field(
        default_factory=lambda: [128, 64]
    )

    n_parameters: int = 12
    n_leads: int = 8
    n_time_points: int = 450
    dt_seconds: float = 0.001
    training_data_path: str = "data/pinn_training_data.npz"
    output_dir: str = "results/pinn_model"
