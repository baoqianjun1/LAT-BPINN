# LAT-BPINN

Geometry-specific prediction of ventricular activation times and eight-lead ECGs, with Bayesian waveform intervals and simulator-verified parameter inference.

This repository contains the core training and search code. Supply your own paired simulations and a pseudo-diffusion reaction–Eikonal (PDRE) simulator. No datasets, trained weights, clinical preprocessing scripts or study-specific experiment runners are bundled.

## Training

Use Python 3.9 or later. Run from the repository root in a virtual environment.

```sh
python -m pip install -r requirements.txt
python -m lat_bpinn.train --data paired.npz --output-dir results
python -m lat_bpinn.bayes --data paired.npz --checkpoint results/pinn_model.pt
```

Use the same archive and case order in both commands. Train separately for each geometry. The default split is 70/15/15 by case. The second command freezes the LAT network, fits a diagonal Gaussian weight posterior and saves results/bayesian.pt. Load only trusted checkpoints.

## Input archive

Use numeric NumPy arrays and a Unicode array for names. N is the number of cases (at least 30), M the number of mesh nodes (at least 24), R the number of candidate roots and P the number of parameters.

| NPZ key | Shape | Meaning |
|---|---|---|
| parameters | N × P | Physical parameter values |
| parameter_names, parameter_low, parameter_high | P each | Column names and prior bounds |
| ecgs | N × 450 × 8 | Samples at 1 ms intervals in lead order I, II, V1–V6 |
| lats | N × M | Local activation times in ms |
| node_xyz | M × 3 | Coordinates in cm |
| node_fibre_sheet_normal | M × 3 × 3 | Fibre, sheet and normal vectors as columns |
| node_speed_region | M | 0 myocardium, 1 dense or 2 sparse endocardium |
| candidate_root_node_indices | R | Zero-based mesh indices |
| candidate_root_node_distances | R | Conduction distances in cm |
| root_masks | N × R | Binary active-root indicators |
| root_delays_ms | N × R | Optional delays, default zero |

For the 12-parameter model use this column order. Speeds are in cm/ms and APDs in ms.

```text
transmural_speed endo_dense_speed endo_sparse_speed apd_max apd_min
g_vc_ab g_vc_aprt g_vc_rvlv g_vc_tm purkinje_speed lv_root_fraction rv_root_fraction
```

## Prediction and inversion

The function below takes a target ECG of shape (450, 8) and a callable that accepts one physical parameter vector and returns a PDRE waveform in the same units, time grid and lead order. Use a matching geometry and the training simulator's activation clock. The example uses the validation split for discrepancy calibration. Reserve separate cases for assessing calibration.

```python
import numpy as np
import torch
from lat_bpinn.bayes import build, predict, interval
from lat_bpinn.search import calibrate, invert

def reconstruct(target, simulate):
    cp = torch.load("results/bayesian.pt", map_location="cpu", weights_only=False)
    model = build(cp, "cuda" if torch.cuda.is_available() else "cpu")
    idx = cp["split_indices"]["validation"]
    with np.load("paired.npz") as data:
        p, y = data["parameters"][idx], data["ecgs"][idx]
    correction = calibrate(p, y, predict(model, cp, p, seed=20261030))
    theta, mse, calls = invert(model, cp, target, simulate, correction)
    samples = predict(model, cp, theta[None])
    lower, upper = interval(samples, cp["q90"])
    return theta, mse, calls, samples.mean(0)[0], lower[0], upper[0]
```

The returned MSE measures the best simulator fit. The mean and 90% intervals describe surrogate ECG predictions conditional on the returned parameters. They do not quantify uncertainty in the inferred parameters.
