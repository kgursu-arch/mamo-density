"""Heads on cached ResNet-18 features: linear + dropout, and a Bayesian linear layer (LOCKED_RULES section 4)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from mass_common import FEAT_DIR, FLIP_NAME, SEED, SPLIT_CSV

N_FEAT, N_PASS = 512, 30
DROPOUT = 0.3
PRIOR_W, PRIOR_B = 0.088, 1.0


def load_features(name: str, keys: list[str]) -> np.ndarray:
    with np.load(FEAT_DIR / f"{name}.npz") as z:
        pos = {k: i for i, k in enumerate(z["keys"].tolist())}
        return z["x"][[pos[k] for k in keys]]


def load_train_val() -> dict:
    """Train/val features and labels only. Cal and test rows are dropped before any label is used."""
    df = pd.read_csv(SPLIT_CSV)
    tr, va = df[df.split == "train"], df[df.split == "val"]
    x = load_features("clean", tr.key.tolist())
    mean, std = x.mean(0, dtype=np.float64), np.maximum(x.std(0, dtype=np.float64), 1e-6)
    scale = lambda a: torch.tensor((a - mean) / std, dtype=torch.float32)  # noqa: E731
    y = torch.tensor(tr.label.values, dtype=torch.float32)
    return {"mean": mean, "std": std, "n_train": len(tr), "train_rate": float(tr.label.mean()),
            "x_train": torch.cat([scale(x), scale(load_features(FLIP_NAME, tr.key.tolist()))]),
            "y_train": torch.cat([y, y]), "x_val": scale(load_features("clean", va.key.tolist())),
            "y_val": va.label.values, "val": va.reset_index(drop=True)}


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=np.float64)))


# ---- deterministic / MC Dropout ----
class DropoutHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.drop = nn.Dropout(DROPOUT)
        self.fc = nn.Linear(N_FEAT, 1)

    def forward(self, x):
        return self.fc(self.drop(x)).squeeze(1)


def enable_only_dropout(model: nn.Module) -> None:
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()


@torch.no_grad()
def deterministic_logits(model: nn.Module, x: torch.Tensor) -> np.ndarray:
    model.eval()
    return model(x).double().numpy()


@torch.no_grad()
def mc_probs(model: nn.Module, x: torch.Tensor, seed: int = SEED, n: int = N_PASS) -> np.ndarray:
    """(n, cases) probabilities; same seed -> same masks. Leaves the global random state untouched."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        enable_only_dropout(model)
        out = np.stack([sigmoid(model(x).double().numpy()) for _ in range(n)])
    model.eval()
    return out


# ---- Bayes by Backprop ----
def inv_softplus(s: float) -> float:
    return math.log(math.expm1(s))


def kl_gauss(mu: torch.Tensor, sd: torch.Tensor, prior_sd: float) -> torch.Tensor:
    """KL( N(mu, sd^2) || N(0, prior_sd^2) ), summed."""
    return (math.log(prior_sd) - torch.log(sd) + (sd ** 2 + mu ** 2) / (2 * prior_sd ** 2) - 0.5).sum()


class BayesLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.w_mu = nn.Parameter(torch.zeros(N_FEAT))
        self.w_rho = nn.Parameter(torch.full((N_FEAT,), inv_softplus(PRIOR_W / 2)))
        self.b_mu = nn.Parameter(torch.zeros(1))
        self.b_rho = nn.Parameter(torch.full((1,), inv_softplus(PRIOR_B / 2)))

    def forward(self, x, eps_w=None, eps_b=None):
        """One weight draw, shared by every row of x."""
        eps_w = torch.randn(N_FEAT) if eps_w is None else eps_w
        eps_b = torch.randn(1) if eps_b is None else eps_b
        return x @ (self.w_mu + F.softplus(self.w_rho) * eps_w) + self.b_mu + F.softplus(self.b_rho) * eps_b

    def kl(self):
        return kl_gauss(self.w_mu, F.softplus(self.w_rho), PRIOR_W) + kl_gauss(self.b_mu, F.softplus(self.b_rho), PRIOR_B)


@torch.no_grad()
def bayes_probs(model: BayesLinear, x: torch.Tensor, seed: int = SEED, n: int = N_PASS) -> np.ndarray:
    """(n, cases) probabilities from n seeded weight draws."""
    g = torch.Generator().manual_seed(seed)
    return np.stack([sigmoid(model(x, torch.randn(N_FEAT, generator=g), torch.randn(1, generator=g)).double().numpy())
                     for _ in range(n)])
