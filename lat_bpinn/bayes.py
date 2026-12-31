"""Bayesian fine-tuning and calibrated ECG prediction."""
import argparse
from pathlib import Path
import numpy as np
from .model import NormalizedResidualLAT
from contextlib import contextmanager
import torch
from torch import nn
from torch.func import functional_call

class BayesianWeightPINN(nn.Module):

    def __init__(self, base, prior_std=1.0, initial_std=0.001, frozen_prefixes=()):
        super().__init__()
        if prior_std <= 0 or initial_std <= 0:
            raise ValueError('Positive scales required')
        self.base = base
        named = [(n, p) for (n, p) in base.named_parameters() if not n.startswith(tuple(frozen_prefixes))]
        self.names = [n for (n, _) in named]
        self.means = nn.ParameterList([nn.Parameter(p.detach().clone()) for (_, p) in named])
        rho = torch.log(torch.expm1(torch.tensor(initial_std)))
        self.rhos = nn.ParameterList([nn.Parameter(torch.full_like(p, rho.item())) for (_, p) in named])
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.prior_std = float(prior_std)
        self._draw = None

    def stds(self):
        return [torch.nn.functional.softplus(x) + 1e-08 for x in self.rhos]

    def draw(self, mean_only=False):
        return {n: m if mean_only else m + s * torch.randn_like(m) for (n, m, s) in zip(self.names, self.means, self.stds())}

    @contextmanager
    def sampled_function(self, mean_only=False):
        old = self._draw
        self._draw = self.draw(mean_only)
        try:
            yield self
        finally:
            self._draw = old

    def forward(self, *args, **kwargs):
        if self._draw is None:
            raise RuntimeError('Use sampled_function() for coherent weight sampling')
        return functional_call(self.base, self._draw, args, kwargs, strict=False)

    def kl_divergence(self):
        v = self.prior_std ** 2
        return sum(((torch.log(self.prior_std / s) + (s * s + m * m) / (2 * v) - 0.5).sum() for (m, s) in zip(self.means, self.stds())))

class Dispatch(nn.Module):

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, mode, p, x):
        if mode == 'ecg':
            return self.model.predict_waveform(p, x)
        if mode == 'lat':
            return self.model.predict_lat(p, x)
        raise ValueError(mode)


def build(cp, device):
    base = NormalizedResidualLAT(**cp["model_config"])
    base.load_state_dict(cp["model_state_dict"])
    model = BayesianWeightPINN(Dispatch(base), frozen_prefixes=("model.lat_network.",))
    if "posterior" in cp:
        model.load_state_dict(cp["posterior"])
    return model.to(device)


@torch.no_grad()
def predict(model, cp, parameters, draws=32, seed=20261106):
    """Return ECG draws [draw, case, time, lead] in the original amplitude scale."""
    device = next(model.parameters()).device
    p = torch.as_tensor(parameters, device=device, dtype=torch.float32)
    t = torch.as_tensor(cp["time_grid"], device=device)
    model.eval()
    outputs = []
    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
        torch.manual_seed(seed)
        for _ in range(draws):
            with model.sampled_function():
                outputs.append(torch.cat([model("ecg", b, t).cpu() for b in p.split(16)]))
    return torch.stack(outputs).numpy() * cp["ecg_std"] + cp["ecg_mean"]


def interval(samples, multiplier):
    centre = samples.mean(0)
    width = multiplier * np.maximum(samples.std(0), 1e-6)
    return centre - width, centre + width


def main():
    from .config import PINNConfig
    from .train import loss_terms

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    # Only load a trusted local checkpoint produced by the training command.
    cp = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = PINNConfig(**cp["training_config"])
    torch.manual_seed(cfg.seed)
    model = build(cp, args.device)
    optimizer = torch.optim.AdamW([
        dict(params=model.means, lr=2e-5), dict(params=model.rhos, lr=4e-4)
    ], weight_decay=0.)
    count = sum(w.numel() for w in model.means)
    t = torch.as_tensor(cp["time_grid"], device=args.device)
    with np.load(args.data) as data:
        p = torch.as_tensor(data["parameters"], dtype=torch.float32, device=args.device)
        y = data["ecgs"].astype(np.float32)
        if tuple(data["parameter_names"]) != tuple(cp["parameter_names"]):
            raise ValueError("Parameter order differs from training")
    target = torch.as_tensor((y - cp["ecg_mean"]) / cp["ecg_std"], device=args.device)
    train = torch.as_tensor(cp["split_indices"]["train"], device=args.device)
    val = cp["split_indices"]["validation"]
    best = np.inf
    for epoch in range(1, args.epochs + 1):
        model.train()
        for b in train[torch.randperm(len(train), device=args.device)].split(cfg.batch_size):
            optimizer.zero_grad(set_to_none=True)
            for _ in range(3):
                with model.sampled_function():
                    loss = loss_terms(model("ecg", p[b], t), target[b], cfg)["total"]
                    (loss / 3).backward()
            (1e-4 * model.kl_divergence() / count).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
        if epoch % 5 == 0 or epoch == args.epochs:
            samples = predict(model, cp, p[val], seed=20261030)
            error = samples.mean(0) - y[val]
            score = np.sqrt(np.mean(error[:, :200] ** 2))
            print(f"Epoch {epoch}, validation RMSE {score:.6g}")
            if score < best:
                best = score
                residual = np.abs(error) / np.maximum(samples.std(0), 1e-6)
                cp["q90"] = float(np.quantile(residual, .9, method="higher"))
                cp["posterior"] = model.state_dict()
                torch.save(cp, args.checkpoint.with_name("bayesian.pt"))


if __name__ == "__main__":
    main()
