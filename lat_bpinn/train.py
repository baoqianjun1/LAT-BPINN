"""Train a geometry-specific surrogate on paired simulator outputs."""
from __future__ import annotations

import argparse
import copy
import random
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from .config import PINNConfig
from .model import NormalizedResidualLAT as ECG_PINN

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_paired_data(
    path: Path,
    n_parameters: Optional[int],
    n_time: int,
    n_leads: int,
    require_all_parameters_vary: bool = True,
) -> tuple[
    np.ndarray,
    np.ndarray,
    Optional[np.ndarray],
    Optional[np.ndarray],
    Optional[np.ndarray],
    Optional[np.ndarray],
    Optional[np.ndarray],
    Optional[np.ndarray],
    Optional[np.ndarray],
    np.ndarray,
    np.ndarray,
    tuple[str, ...],
]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Paired simulation dataset not found: {path}. "
            "Generate real parameter-to-ECG simulations before training."
        )
    with np.load(path, allow_pickle=False) as data:
        missing = {"parameters", "ecgs"}.difference(data.files)
        if missing:
            raise KeyError(f"Dataset is missing NPZ keys: {sorted(missing)}")
        parameters = np.asarray(data["parameters"], dtype=np.float32)
        ecgs = np.asarray(data["ecgs"], dtype=np.float32)
        lats = (
            np.asarray(data["lats"], dtype=np.float32)
            if "lats" in data.files and data["lats"].size
            else None
        )
        node_xyz = (
            np.asarray(data["node_xyz"], dtype=np.float32)
            if "node_xyz" in data.files and data["node_xyz"].size
            else None
        )
        root_masks = (
            np.asarray(data["root_masks"], dtype=np.float32)
            if "root_masks" in data.files and data["root_masks"].size
            else None
        )
        node_fibre_sheet_normal = (
            np.asarray(data["node_fibre_sheet_normal"], dtype=np.float32)
            if "node_fibre_sheet_normal" in data.files
            and data["node_fibre_sheet_normal"].size
            else None
        )
        node_speed_region = (
            np.asarray(data["node_speed_region"], dtype=np.int64)
            if "node_speed_region" in data.files and data["node_speed_region"].size
            else None
        )
        candidate_root_node_indices = (
            np.asarray(data["candidate_root_node_indices"], dtype=np.int64)
            if "candidate_root_node_indices" in data.files
            and data["candidate_root_node_indices"].size
            else None
        )
        candidate_root_node_distances = (
            np.asarray(data["candidate_root_node_distances"], dtype=np.float32)
            if "candidate_root_node_distances" in data.files
            and data["candidate_root_node_distances"].size
            else None
        )
        parameter_low = np.asarray(
            data["parameter_low"],
            dtype=np.float32,
        )
        parameter_high = np.asarray(
            data["parameter_high"],
            dtype=np.float32,
        )
        parameter_names = ()
        if "parameter_names" in data.files:
            parameter_names = tuple(str(name) for name in data["parameter_names"].tolist())
        if n_parameters is None:
            n_parameters = len(parameter_names)
        elif n_parameters != len(parameter_names):
            raise ValueError(
                "Configured parameter count does not match dataset parameter_names. "
                f"Expected {n_parameters}, got {len(parameter_names)}"
            )

    if parameters.ndim != 2 or parameters.shape[1] != n_parameters:
        raise ValueError(
            f"Expected parameters [N, {n_parameters}], got {parameters.shape}"
        )
    if ecgs.ndim != 3 or ecgs.shape[0] != parameters.shape[0]:
        raise ValueError("ECGs must be [N, time, leads] and align with parameters")
    if lats is not None:
        if lats.ndim != 2 or lats.shape[0] != parameters.shape[0]:
            raise ValueError("LATs must be [N, nodes] and align with parameters")
        if node_xyz is None:
            raise ValueError("Dataset contains lats but is missing node_xyz")
        if node_xyz.ndim != 2 or node_xyz.shape != (lats.shape[1], 3):
            raise ValueError(
                f"Expected node_xyz {(lats.shape[1], 3)}, got {node_xyz.shape}"
            )
    n_nodes = None if node_xyz is None else node_xyz.shape[0]
    if node_fibre_sheet_normal is not None and node_fibre_sheet_normal.shape != (
        n_nodes,
        3,
        3,
    ):
        raise ValueError(
            "node_fibre_sheet_normal must have shape [n_nodes, 3, 3]"
        )
    if node_speed_region is not None:
        if node_speed_region.shape != (n_nodes,):
            raise ValueError("node_speed_region must have shape [n_nodes]")
        if not np.isin(node_speed_region, (0, 1, 2)).all():
            raise ValueError("node_speed_region values must be 0, 1, or 2")
    if root_masks is not None:
        if root_masks.ndim != 2 or root_masks.shape[0] != parameters.shape[0]:
            raise ValueError("root_masks must be [N, n_candidate_roots]")
        n_roots = root_masks.shape[1]
        if (
            candidate_root_node_indices is not None
            and candidate_root_node_indices.shape != (n_roots,)
        ):
            raise ValueError("candidate_root_node_indices has the wrong shape")
        if (
            candidate_root_node_distances is not None
            and candidate_root_node_distances.shape != (n_roots,)
        ):
            raise ValueError("candidate_root_node_distances has the wrong shape")
        if candidate_root_node_indices is not None and (
            n_nodes is None
            or np.any(candidate_root_node_indices < 0)
            or np.any(candidate_root_node_indices >= n_nodes)
        ):
            raise ValueError("candidate root node index is outside node_xyz")
    if parameter_low.shape != (n_parameters,) or parameter_high.shape != (n_parameters,):
        raise ValueError("parameter_low/high in the NPZ have the wrong shape")
    if np.any(parameter_high <= parameter_low):
        raise ValueError("Every parameter upper bound must exceed its lower bound")
    if ecgs.shape[1:] == (n_leads, n_time):
        ecgs = ecgs.transpose(0, 2, 1)
    if ecgs.shape[1:] != (n_time, n_leads):
        raise ValueError(
            f"Expected ECGs [N, {n_time}, {n_leads}], got {ecgs.shape}. "
            "Resample in the simulator with an explicit physical time grid."
        )
    if not np.isfinite(parameters).all() or not np.isfinite(ecgs).all():
        raise ValueError("Dataset contains NaN or infinity")
    if lats is not None and not np.isfinite(lats).all():
        raise ValueError("Dataset LATs contain NaN or infinity")
    if node_xyz is not None and not np.isfinite(node_xyz).all():
        raise ValueError("Dataset node_xyz contains NaN or infinity")
    if parameters.shape[0] < 30:
        raise ValueError("At least 30 paired simulations are required for a split")
    if require_all_parameters_vary and np.any(np.ptp(parameters, axis=0) < 1e-7):
        raise ValueError("At least one parameter is constant in the dataset")
    sample_variation = np.std(ecgs, axis=0).mean()
    if sample_variation < 1e-7:
        raise ValueError(
            "ECGs do not vary between samples; verify that parameters were passed "
            "into the real forward simulator"
        )
    if np.any(parameters < parameter_low - 1e-6) or np.any(
        parameters > parameter_high + 1e-6
    ):
        raise ValueError("At least one parameter lies outside the configured prior")
    if np.any(parameters[:, 3] <= parameters[:, 4]):
        raise ValueError("Every sample must satisfy apd_max > apd_min")
    return (
        np.ascontiguousarray(parameters),
        np.ascontiguousarray(ecgs),
        None if lats is None else np.ascontiguousarray(lats),
        None if node_xyz is None else np.ascontiguousarray(node_xyz),
        None if root_masks is None else np.ascontiguousarray(root_masks),
        (
            None
            if node_fibre_sheet_normal is None
            else np.ascontiguousarray(node_fibre_sheet_normal)
        ),
        None if node_speed_region is None else np.ascontiguousarray(node_speed_region),
        (
            None
            if candidate_root_node_indices is None
            else np.ascontiguousarray(candidate_root_node_indices)
        ),
        (
            None
            if candidate_root_node_distances is None
            else np.ascontiguousarray(candidate_root_node_distances)
        ),
        parameter_low,
        parameter_high,
        parameter_names,
    )

def split_indices(
    n_samples: int, validation_fraction: float, test_fraction: float, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if validation_fraction <= 0 or test_fraction <= 0:
        raise ValueError("Validation and test fractions must be positive")
    if validation_fraction + test_fraction >= 0.5:
        raise ValueError("Validation plus test fraction must be below 0.5")
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_samples)
    n_test = max(1, round(n_samples * test_fraction))
    n_validation = max(1, round(n_samples * validation_fraction))
    test = order[:n_test]
    validation = order[n_test : n_test + n_validation]
    train = order[n_test + n_validation :]
    return train, validation, test


def make_loader(
    parameters: np.ndarray,
    ecgs_normalised: np.ndarray,
    lats_normalised: Optional[np.ndarray],
    root_masks: Optional[np.ndarray],
    indices: np.ndarray,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    root_boundary_targets_ms: Optional[np.ndarray] = None,
) -> DataLoader:
    tensors = [
        torch.from_numpy(parameters[indices]),
        torch.from_numpy(ecgs_normalised[indices]),
    ]
    if lats_normalised is not None:
        tensors.append(torch.from_numpy(lats_normalised[indices]))
    if root_masks is not None:
        if lats_normalised is None:
            raise ValueError("root_masks require LAT training data")
        tensors.append(torch.from_numpy(root_masks[indices]))
    if root_boundary_targets_ms is not None:
        if root_masks is None:
            raise ValueError("Root boundary targets require root masks")
        tensors.append(torch.from_numpy(root_boundary_targets_ms[indices]))
    dataset = TensorDataset(*tensors)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )


def correlation_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    prediction = prediction - prediction.mean(dim=1, keepdim=True)
    target = target - target.mean(dim=1, keepdim=True)
    numerator = torch.sum(prediction * target, dim=1)
    denominator = torch.sqrt(
        torch.sum(prediction.square(), dim=1)
        * torch.sum(target.square(), dim=1)
        + 1e-8
    )
    return 1.0 - (numerator / denominator).mean()


def load_root_delays_ms(path: Path, sample_count: int, root_count: int) -> np.ndarray:
    with np.load(path, allow_pickle=False) as data:
        delays = (
            np.asarray(data["root_delays_ms"], dtype=np.float64)
            if "root_delays_ms" in data.files and data["root_delays_ms"].size
            else np.zeros((sample_count, root_count), dtype=np.float64)
        )
    if delays.shape != (sample_count, root_count):
        raise ValueError("root_delays_ms must match the sample/root mask shape")
    if not np.isfinite(delays).all() or np.any(delays < 0.0):
        raise ValueError("Root delays must be finite and nonnegative")
    return delays


def simulator_root_source_times_ms(
    parameters: np.ndarray,
    parameter_names: Sequence[str],
    root_masks: np.ndarray,
    root_distances: np.ndarray,
    root_delays_ms: np.ndarray,
) -> np.ndarray:
    """Source schedule in the simulator's earliest-source, round+1 ms clock.

    The earliest active source is computed before root subsampling. These are
    source injection times, not necessarily the first tissue activation times:
    another source may activate a selected root earlier.
    """
    parameters = np.asarray(parameters, dtype=np.float64)
    masks = np.asarray(root_masks) > 0.5
    distances = np.asarray(root_distances, dtype=np.float64).reshape(-1)
    delays = np.asarray(root_delays_ms, dtype=np.float64)
    if masks.shape != delays.shape or masks.shape != (len(parameters), len(distances)):
        raise ValueError("Inconsistent root schedule shapes")
    if not masks.any(axis=1).all():
        raise ValueError("Every sample must select at least one root")
    speed = parameters[:, tuple(map(str, parameter_names)).index("purkinje_speed")]
    if (not np.isfinite(speed).all() or np.any(speed <= 0)
            or not np.isfinite(distances).all() or np.any(distances < 0)
            or not np.isfinite(delays).all() or np.any(delays < 0)):
        raise ValueError("Invalid Purkinje source inputs")
    arrival = distances[None, :] / speed[:, None] + delays
    first = np.where(masks, arrival, np.inf).min(axis=1, keepdims=True)
    return (np.round(arrival - first) + 1.0).astype(np.float32)


def simulator_root_boundary_error_ms(
    prediction_ms: torch.Tensor,
    source_ms: torch.Tensor,
    observed_ms: torch.Tensor,
) -> torch.Tensor:
    """Equality for effective sources, an upper bound for superseded sources.

    Simulator LAT labels identify sources already reached by another wave.
    Their scheduled source time is an upper bound, not an equality condition.
    A half-ms margin tolerates floating point decoding of integer LAT labels.
    """
    error = prediction_ms - source_ms
    superseded = observed_ms < source_ms - 0.5
    return torch.where(superseded, torch.relu(error), error)


def per_lead_shape_normalise(signal: torch.Tensor) -> torch.Tensor:
    centred = signal - signal.mean(dim=1, keepdim=True)
    scale = (
        centred.amax(dim=1, keepdim=True) - centred.amin(dim=1, keepdim=True)
    ).clamp_min(1e-4)
    return centred / scale


def loss_terms(
    prediction: torch.Tensor, target: torch.Tensor, config: PINNConfig
) -> Dict[str, torch.Tensor]:
    data = F.mse_loss(prediction, target)
    # Matching finite differences preserves QRS slopes without imposing an
    # unjustified smoothness penalty that would flatten the complex.
    gradient = F.mse_loss(
        prediction[:, 1:, :] - prediction[:, :-1, :],
        target[:, 1:, :] - target[:, :-1, :],
    )
    correlation = correlation_loss(prediction, target)
    qrs_stop = int(round((config.qrs_end_ms / 1000.0) / config.dt_seconds))
    qrs_stop = min(max(qrs_stop, 2), prediction.shape[1])
    qrs = F.mse_loss(prediction[:, :qrs_stop, :], target[:, :qrs_stop, :])
    qrs_gradient = F.mse_loss(
        prediction[:, 1:qrs_stop, :] - prediction[:, : qrs_stop - 1, :],
        target[:, 1:qrs_stop, :] - target[:, : qrs_stop - 1, :],
    )
    qrs_shape = F.mse_loss(
        per_lead_shape_normalise(prediction[:, :qrs_stop, :]),
        per_lead_shape_normalise(target[:, :qrs_stop, :]),
    )
    t_start = int(round((config.t_wave_start_ms / 1000.0) / config.dt_seconds))
    t_stop = int(round((config.t_wave_end_ms / 1000.0) / config.dt_seconds))
    t_start = min(max(t_start, 0), prediction.shape[1] - 2)
    t_stop = min(max(t_stop, t_start + 2), prediction.shape[1])
    prediction_t = prediction[:, t_start:t_stop, :]
    target_t = target[:, t_start:t_stop, :]
    t_wave = F.mse_loss(prediction_t, target_t)
    t_wave_gradient = F.mse_loss(
        prediction_t[:, 1:, :] - prediction_t[:, :-1, :],
        target_t[:, 1:, :] - target_t[:, :-1, :],
    )
    t_wave_shape = F.mse_loss(
        per_lead_shape_normalise(prediction_t),
        per_lead_shape_normalise(target_t),
    )
    t_wave_correlation = correlation_loss(prediction_t, target_t)
    total = (
        config.lambda_data * data
        + config.lambda_gradient * gradient
        + config.lambda_correlation * correlation
        + config.lambda_qrs * qrs
        + config.lambda_qrs_gradient * qrs_gradient
        + config.lambda_qrs_shape * qrs_shape
        + config.lambda_t_wave * t_wave
        + config.lambda_t_wave_gradient * t_wave_gradient
        + config.lambda_t_wave_shape * t_wave_shape
        + config.lambda_t_wave_correlation * t_wave_correlation
    )
    return {
        "total": total,
        "data": data,
        "gradient": gradient,
        "correlation": correlation,
        "qrs": qrs,
        "qrs_gradient": qrs_gradient,
        "qrs_shape": qrs_shape,
        "t_wave": t_wave,
        "t_wave_gradient": t_wave_gradient,
        "t_wave_shape": t_wave_shape,
        "t_wave_correlation": t_wave_correlation,
    }


class Trainer:
    def __init__(
        self,
        model: ECG_PINN,
        config: PINNConfig,
        device: torch.device,
        time_grid: torch.Tensor,
        ecg_mean: np.ndarray,
        ecg_std: np.ndarray,
        node_xyz: Optional[np.ndarray] = None,
        lat_mean: Optional[np.ndarray] = None,
        lat_std: Optional[np.ndarray] = None,
        node_fibre_sheet_normal: Optional[np.ndarray] = None,
        node_speed_region: Optional[np.ndarray] = None,
        candidate_root_node_indices: Optional[np.ndarray] = None,
        candidate_root_node_distances: Optional[np.ndarray] = None,
        parameter_names: Sequence[str] = (),
        root_boundary_reference: str = "legacy",
    ):
        self.model = model.to(device)
        self.config = config
        self.device = device
        if root_boundary_reference not in ("legacy", "simulator-source"):
            raise ValueError("Unknown root boundary reference")
        self.root_boundary_reference = root_boundary_reference
        self.time_grid = time_grid.to(device)
        self.ecg_mean = torch.as_tensor(ecg_mean, device=device)
        self.ecg_std = torch.as_tensor(ecg_std, device=device)
        self.node_xyz = (
            None
            if node_xyz is None
            else torch.as_tensor(node_xyz, dtype=torch.float32, device=device)
        )
        self.lat_mean = (
            None
            if lat_mean is None
            else torch.as_tensor(lat_mean, dtype=torch.float32, device=device)
        )
        self.lat_std = (
            None
            if lat_std is None
            else torch.as_tensor(lat_std, dtype=torch.float32, device=device)
        )
        self.node_fibre_sheet_normal = (
            None
            if node_fibre_sheet_normal is None
            else torch.as_tensor(
                node_fibre_sheet_normal, dtype=torch.float32, device=device
            )
        )
        self.node_speed_region = (
            None
            if node_speed_region is None
            else torch.as_tensor(node_speed_region, dtype=torch.long, device=device)
        )
        self.candidate_root_node_indices = (
            None
            if candidate_root_node_indices is None
            else torch.as_tensor(
                candidate_root_node_indices, dtype=torch.long, device=device
            )
        )
        self.candidate_root_node_distances = (
            None
            if candidate_root_node_distances is None
            else torch.as_tensor(
                candidate_root_node_distances, dtype=torch.float32, device=device
            )
        )
        self.parameter_index = {
            str(name): index for index, name in enumerate(parameter_names)
        }
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=0.5,
            patience=max(10, config.patience // 4),
            min_lr=config.min_learning_rate,
        )
        amp_enabled = config.use_amp and device.type == "cuda"
        self.scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
        self.amp_enabled = amp_enabled

    def _sample_nodes(self, requested: int) -> torch.Tensor:
        if self.node_xyz is None:
            raise RuntimeError("node_xyz is required for LAT physics training")
        n_nodes = self.node_xyz.shape[0]
        n_sample = min(max(1, int(requested)), n_nodes)
        return torch.randperm(n_nodes, device=self.device)[:n_sample]

    def _sample_eikonal_nodes(self, requested: int) -> torch.Tensor:
        """Stratify collocation points across myocardium and endocardial regions."""
        if self.node_speed_region is None:
            return self._sample_nodes(requested)
        requested = min(max(1, int(requested)), self.node_speed_region.numel())
        present = [
            region
            for region in (0, 1, 2)
            if torch.any(self.node_speed_region == region)
        ]
        per_region = max(1, requested // len(present))
        selected = []
        for region in present:
            pool = torch.nonzero(
                self.node_speed_region == region, as_tuple=False
            ).flatten()
            selected.append(
                pool[torch.randperm(pool.numel(), device=self.device)[:per_region]]
            )
        indices = torch.cat(selected)
        if indices.numel() < requested:
            extra = self._sample_nodes(requested - indices.numel())
            indices = torch.unique(torch.cat((indices, extra)))
        return indices[:requested]

    def lat_loss_terms(
        self,
        parameters: torch.Tensor,
        target_lat: torch.Tensor,
        root_masks: Optional[torch.Tensor],
        training: bool,
        root_boundary_targets_ms: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if self.node_xyz is None or self.lat_mean is None or self.lat_std is None:
            raise RuntimeError("LAT physical fields are missing")

        terms: Dict[str, torch.Tensor] = {}
        lat_indices = self._sample_nodes(self.config.lat_sample_nodes)
        xyz = self.node_xyz[lat_indices]
        prediction_lat = self.model.predict_lat(parameters, xyz)
        target_subset = target_lat[:, lat_indices]
        lat = F.mse_loss(prediction_lat, target_subset)
        terms["lat"] = lat

        if self.config.lambda_eikonal > 0.0:
            if (
                self.node_fibre_sheet_normal is None
                or self.node_speed_region is None
            ):
                raise RuntimeError(
                    "Anisotropic Eikonal loss requires node fibre/sheet/normal "
                    "directions and node_speed_region in the training dataset"
                )
            eikonal_indices = self._sample_eikonal_nodes(
                self.config.eikonal_sample_nodes
            )
            xyz_eikonal = (
                self.node_xyz[eikonal_indices]
                .unsqueeze(0)
                .expand(parameters.shape[0], -1, -1)
                .clone()
                .detach()
                .requires_grad_(True)
            )
            with torch.enable_grad():
                pred_norm = self.model.predict_lat(parameters, xyz_eikonal)
                pred_ms = pred_norm * self.lat_std + self.lat_mean
                grad_xyz = torch.autograd.grad(
                    pred_ms.sum(),
                    xyz_eikonal,
                    create_graph=training,
                    retain_graph=training,
                )[0]
            fsn = self.node_fibre_sheet_normal[eikonal_indices]
            directional_gradient = torch.einsum("bni,nij->bnj", grad_xyz, fsn)
            sheet_speed = parameters[
                :, self.parameter_index["transmural_speed"]
            ].clamp_min(1e-6)
            dense_speed = parameters[
                :, self.parameter_index["endo_dense_speed"]
            ].clamp_min(1e-6)
            sparse_speed = parameters[
                :, self.parameter_index["endo_sparse_speed"]
            ].clamp_min(1e-6)
            anisotropic_norm = torch.sqrt(
                (
                    self.config.eikonal_fibre_speed
                    * directional_gradient[..., 0]
                ).square()
                + (sheet_speed[:, None] * directional_gradient[..., 1]).square()
                + (
                    self.config.eikonal_normal_speed
                    * directional_gradient[..., 2]
                ).square()
                + 1e-12
            )
            isotropic_gradient_norm = torch.linalg.norm(grad_xyz, dim=-1)
            region = self.node_speed_region[eikonal_indices]
            propagation_norm = anisotropic_norm
            propagation_norm = torch.where(
                region[None, :] == 1,
                dense_speed[:, None] * isotropic_gradient_norm,
                propagation_norm,
            )
            propagation_norm = torch.where(
                region[None, :] == 2,
                sparse_speed[:, None] * isotropic_gradient_norm,
                propagation_norm,
            )
            region_losses = []
            for region_id in (0, 1, 2):
                mask = region == region_id
                if torch.any(mask):
                    region_losses.append(
                        torch.mean((propagation_norm[:, mask] - 1.0).square())
                    )
            eikonal = torch.stack(region_losses).mean()
        else:
            eikonal = torch.zeros((), device=self.device)
        terms["eikonal"] = eikonal

        if self.config.lambda_root_boundary > 0.0:
            if (
                root_masks is None
                or self.candidate_root_node_indices is None
                or self.candidate_root_node_distances is None
            ):
                raise RuntimeError(
                    "Root boundary loss requires root masks, root node indices, "
                    "and Purkinje distances in the training dataset"
                )
            root_count = self.candidate_root_node_indices.numel()
            sampled_root_count = min(
                max(1, self.config.root_boundary_sample_nodes), root_count
            )
            root_selection = torch.randperm(root_count, device=self.device)[
                :sampled_root_count
            ]
            root_node_indices = self.candidate_root_node_indices[root_selection]
            root_xyz = self.node_xyz[root_node_indices]
            root_prediction_norm = self.model.predict_lat(parameters, root_xyz)
            root_prediction_ms = (
                root_prediction_norm * self.lat_std + self.lat_mean
            )
            purkinje_speed = parameters[
                :, self.parameter_index["purkinje_speed"]
            ].clamp_min(1e-6)
            expected_root_time_ms = (
                self.candidate_root_node_distances[root_selection][None, :]
                / purkinje_speed[:, None]
            )
            if self.root_boundary_reference == "simulator-source":
                if root_boundary_targets_ms is None:
                    raise RuntimeError("Aligned source schedule is missing")
                expected_root_time_ms = root_boundary_targets_ms[:, root_selection]
                observed_root_ms = (
                    target_lat[:, root_node_indices] * self.lat_std + self.lat_mean
                )
                boundary_error_ms = simulator_root_boundary_error_ms(
                    root_prediction_ms, expected_root_time_ms, observed_root_ms
                )
            else:
                boundary_error_ms = root_prediction_ms - expected_root_time_ms
            active_root_mask = root_masks[:, root_selection] > 0.5
            if not torch.any(active_root_mask):
                raise RuntimeError("Batch contains no active Purkinje root nodes")
            root_boundary = F.mse_loss(
                boundary_error_ms[active_root_mask]
                / self.lat_std.squeeze().clamp_min(1e-6),
                torch.zeros_like(root_prediction_ms[active_root_mask]),
            )
        else:
            root_boundary = torch.zeros((), device=self.device)
        terms["root_boundary"] = root_boundary
        return terms

    def run_loader(self, loader: DataLoader, training: bool) -> Dict[str, float]:
        self.model.train(training)
        sums: Dict[str, float] = {}
        n_examples = 0
        for batch in loader:
            parameters, target = batch[:2]
            target_lat = batch[2] if len(batch) > 2 else None
            root_masks = batch[3] if len(batch) > 3 else None
            root_boundary_targets_ms = batch[4] if len(batch) > 4 else None
            parameters = parameters.to(self.device, non_blocking=True)
            target = target.to(self.device, non_blocking=True)
            if target_lat is not None:
                target_lat = target_lat.to(self.device, non_blocking=True)
            if root_masks is not None:
                root_masks = root_masks.to(self.device, non_blocking=True)
            if root_boundary_targets_ms is not None:
                root_boundary_targets_ms = root_boundary_targets_ms.to(
                    self.device, non_blocking=True
                )
            batch_size = parameters.shape[0]

            if training:
                self.optimizer.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(training):
                with torch.cuda.amp.autocast(enabled=self.amp_enabled):
                    prediction = self.model.predict_waveform(parameters, self.time_grid)
                    terms = loss_terms(prediction, target, self.config)
                if target_lat is not None and self.model.enable_lat_head:
                    lat_terms = self.lat_loss_terms(
                        parameters, target_lat, root_masks, training,
                        root_boundary_targets_ms=root_boundary_targets_ms,
                    )
                    terms.update(lat_terms)
                    terms["total"] = (
                        terms["total"]
                        + self.config.lambda_lat * terms["lat"]
                        + self.config.lambda_eikonal * terms["eikonal"]
                        + self.config.lambda_root_boundary
                        * terms["root_boundary"]
                    )
            if training:
                if not torch.isfinite(terms["total"]):
                    raise FloatingPointError("Non-finite training loss")
                self.scaler.scale(terms["total"]).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.gradient_clip_norm
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()

            for name in terms:
                sums.setdefault(name, 0.0)
                sums[name] += float(terms[name].detach()) * batch_size
            n_examples += batch_size
        return {name: value / n_examples for name, value in sums.items()}

    @torch.no_grad()
    def physical_metrics(self, loader: DataLoader) -> Dict[str, float]:
        self.model.eval()
        squared_error = 0.0
        absolute_error = 0.0
        count = 0
        for batch in loader:
            parameters, target = batch[:2]
            parameters = parameters.to(self.device)
            target = target.to(self.device)
            prediction = self.model.predict_waveform(parameters, self.time_grid)
            prediction = prediction * self.ecg_std + self.ecg_mean
            target = target * self.ecg_std + self.ecg_mean
            error = prediction - target
            squared_error += float(error.square().sum())
            absolute_error += float(error.abs().sum())
            count += error.numel()
        return {
            "rmse": float(np.sqrt(squared_error / count)),
            "mae": absolute_error / count,
        }



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=1500)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    config = PINNConfig(training_data_path=str(args.data), output_dir=str(args.output_dir),
                        epochs=args.epochs)
    training_seed = config.seed
    seed_everything(training_seed)
    print(f"Training random seed: {training_seed}; fixed split seed: {config.seed}", flush=True)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Device: {device}")

    paired_data = load_paired_data(
        Path(config.training_data_path),
        None,
        config.n_time_points,
        config.n_leads,
    )
    primary_sample_count = int(paired_data[0].shape[0])
    (
        parameters,
        ecgs,
        lats,
        node_xyz,
        root_masks,
        node_fibre_sheet_normal,
        node_speed_region,
        candidate_root_node_indices,
        candidate_root_node_distances,
        parameter_low,
        parameter_high,
        parameter_names,
    ) = paired_data
    config.n_parameters = int(parameters.shape[1])
    use_lat_physics = (
        config.lambda_lat > 0.0
        or config.lambda_eikonal > 0.0
        or config.lambda_root_boundary > 0.0
    )
    if use_lat_physics and (lats is None or node_xyz is None):
        raise ValueError(
            "LAT physics training requires lats and node_xyz in the NPZ. "
            "Regenerate data with the updated generate_pinn_training_data.py."
        )
    if config.lambda_eikonal > 0.0 and (
        node_fibre_sheet_normal is None or node_speed_region is None
    ):
        raise ValueError(
            "Anisotropic Eikonal training requires node_fibre_sheet_normal and "
            "node_speed_region. Regenerate the NPZ with the updated data generator."
        )
    if config.lambda_eikonal > 0.0 and not {
        "transmural_speed",
        "endo_dense_speed",
        "endo_sparse_speed",
    }.issubset(parameter_names):
        raise ValueError(
            "Anisotropic Eikonal training requires transmural_speed, "
            "endo_dense_speed, and endo_sparse_speed parameters."
        )
    if config.lambda_root_boundary > 0.0 and (
        root_masks is None
        or candidate_root_node_indices is None
        or candidate_root_node_distances is None
        or "purkinje_speed" not in parameter_names
    ):
        raise ValueError(
            "Root boundary training requires root masks, candidate root indices/"
            "distances, and a purkinje_speed parameter."
        )
    train_idx, validation_idx, test_idx = split_indices(
        len(parameters), config.validation_fraction, config.test_fraction, config.seed
    )

    # Fixed statistics from the training partition only prevent data leakage and
    # preserve between-simulation amplitude information.
    ecg_mean = ecgs[train_idx].mean(axis=(0, 1), keepdims=True).astype(np.float32)
    ecg_std = ecgs[train_idx].std(axis=(0, 1), keepdims=True).astype(np.float32)
    ecg_std = np.maximum(ecg_std, 1e-6)
    ecgs_normalised = ((ecgs - ecg_mean) / ecg_std).astype(np.float32)
    if lats is not None and use_lat_physics:
        lat_mean = lats[train_idx].mean(keepdims=True).astype(np.float32)
        lat_std = np.maximum(lats[train_idx].std(keepdims=True), 1e-6).astype(np.float32)
        lats_normalised = ((lats - lat_mean) / lat_std).astype(np.float32)
    else:
        lat_mean = None
        lat_std = None
        lats_normalised = None

    root_boundary_targets_ms = None
    root_source_audit = None
    if config.lambda_root_boundary > 0:
        delays = load_root_delays_ms(
            Path(config.training_data_path), primary_sample_count, root_masks.shape[1]
        )
        root_boundary_targets_ms = simulator_root_source_times_ms(
            parameters, parameter_names, root_masks, candidate_root_node_distances, delays
        )
        train_mask = root_masks[train_idx] > 0.5
        train_root_lat = lats[train_idx][:, candidate_root_node_indices]
        source_delta = (root_boundary_targets_ms[train_idx] - train_root_lat)[train_mask]
        if np.any(source_delta < -0.5):
            raise ValueError("Source schedule precedes simulator labels; check clock/index conventions")
    train_loader = make_loader(
        parameters, ecgs_normalised, lats_normalised, root_masks if use_lat_physics else None,
        train_idx, config.batch_size, True, config.num_workers,
        root_boundary_targets_ms=root_boundary_targets_ms,
    )
    validation_loader = make_loader(
        parameters, ecgs_normalised, lats_normalised, root_masks if use_lat_physics else None,
        validation_idx, config.batch_size, False, config.num_workers,
        root_boundary_targets_ms=root_boundary_targets_ms,
    )
    test_loader = make_loader(
        parameters, ecgs_normalised, lats_normalised, root_masks if use_lat_physics else None,
        test_idx, config.batch_size, False, config.num_workers,
        root_boundary_targets_ms=root_boundary_targets_ms,
    )

    time_grid = torch.arange(config.n_time_points, dtype=torch.float32) * config.dt_seconds
    model = ECG_PINN(
        n_parameters=config.n_parameters,
        hidden_layers=config.hidden_layers,
        activation=config.activation,
        n_leads=config.n_leads,
        dropout_rate=0.0,
        use_residual=True,
        n_fourier_frequencies=config.n_fourier_frequencies,
        enable_lat_head=use_lat_physics,
        lat_hidden_layers=config.lat_hidden_layers,
        enable_shared_parameter_encoder=config.enable_shared_parameter_encoder,
        include_raw_parameters_in_heads=config.include_raw_parameters_in_heads,
        parameter_encoder_hidden_layers=config.parameter_encoder_hidden_layers,
    )
    model.set_input_bounds(
        parameter_low,
        parameter_high,
        float(time_grid[0]),
        float(time_grid[-1]),
    )
    if use_lat_physics:
        model.set_spatial_bounds(torch.from_numpy(node_xyz))
    trainer = Trainer(
        model,
        config,
        device,
        time_grid,
        ecg_mean,
        ecg_std,
        node_xyz=node_xyz if use_lat_physics else None,
        lat_mean=lat_mean,
        lat_std=lat_std,
        node_fibre_sheet_normal=(
            node_fibre_sheet_normal if use_lat_physics else None
        ),
        node_speed_region=node_speed_region if use_lat_physics else None,
        candidate_root_node_indices=(
            candidate_root_node_indices if use_lat_physics else None
        ),
        candidate_root_node_distances=(
            candidate_root_node_distances if use_lat_physics else None
        ),
        parameter_names=parameter_names,
        root_boundary_reference="simulator-source",
    )
    best_validation = float("inf")
    best_state = None
    stale_epochs = 0
    progress = tqdm(range(1, config.epochs + 1), desc="training")
    for epoch in progress:
        train_metrics = trainer.run_loader(train_loader, training=True)
        validation_metrics = trainer.run_loader(validation_loader, training=False)
        trainer.scheduler.step(validation_metrics["total"])
        lr = trainer.optimizer.param_groups[0]["lr"]
        progress.set_postfix(
            train=f"{train_metrics['total']:.4g}",
            val=f"{validation_metrics['total']:.4g}",
            lr=f"{lr:.2g}",
        )

        if validation_metrics["total"] < best_validation - 1e-7:
            best_validation = validation_metrics["total"]
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
        if stale_epochs >= config.patience:
            print(f"Early stopping at epoch {epoch}")
            break

    if best_state is None:
        raise RuntimeError("Training produced no valid checkpoint")
    model.load_state_dict(best_state)
    test_loss = trainer.run_loader(test_loader, training=False)
    test_physical = trainer.physical_metrics(test_loader)

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "format_version": 2,
        "training_seed": training_seed,
        "split_seed": config.seed,
        "root_boundary_reference": "simulator-source",
        "model_state_dict": model.state_dict(),
        "model_config": model.model_config(),
        "training_config": asdict(config),
        "use_lat_physics": use_lat_physics,
        "parameter_names": parameter_names,
        "parameter_low": parameter_low,
        "parameter_high": parameter_high,
        "ecg_mean": ecg_mean,
        "ecg_std": ecg_std,
        "lat_mean": lat_mean,
        "lat_std": lat_std,
        "time_grid": time_grid.numpy(),
        "split_indices": dict(train=train_idx, validation=validation_idx, test=test_idx),
    }
    torch.save(checkpoint, output_dir / "pinn_model.pt")
    print("Test metrics", test_loss, test_physical)


if __name__ == "__main__":
    main()
