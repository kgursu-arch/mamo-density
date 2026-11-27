"""Shared pieces for train_cnn.py / eval_cnn.py."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import Dataset
from torchvision.models import ResNet18_Weights, resnet18

ROOT = Path(__file__).resolve().parents[1]
SPLIT_CSV = ROOT / "splits" / "split.csv"
CACHE_224 = ROOT / "data" / "cache_224"
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class PngDataset(Dataset):
    """Grayscale 224 PNG -> 3-channel ImageNet-normalized tensor."""

    def __init__(self, df: pd.DataFrame, hflip: bool = False):
        self.df = df.reset_index(drop=True)
        self.hflip = hflip

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int):
        r = self.df.iloc[i]
        a = np.asarray(Image.open(CACHE_224 / f"{r.image_id}.png"), dtype=np.float32) / 255.0
        x = torch.from_numpy(a).unsqueeze(0).repeat(3, 1, 1)
        if self.hflip and torch.rand(1).item() < 0.5:
            x = torch.flip(x, dims=[2])
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        return x, int(r.label), i


def build_model() -> nn.Module:
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    for p in model.parameters():
        p.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, 2)  # new head: the only trainable layer
    return model


def freeze_bn_mode(model: nn.Module) -> None:
    """Backbone always in eval mode (BatchNorm keeps ImageNet stats); only fc in train mode."""
    model.eval()
    model.fc.train()


@torch.no_grad()
def predict(model: nn.Module, loader, device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    probs, labels, idxs = [], [], []
    for x, y, i in loader:
        p = torch.softmax(model(x.to(device)), dim=1)[:, 1]
        probs.append(p.cpu().numpy()); labels.append(y.numpy()); idxs.append(i.numpy())
    return np.concatenate(probs), np.concatenate(labels), np.concatenate(idxs)


def missing_pngs(df: pd.DataFrame) -> list[str]:
    return [iid for iid in df.image_id if not (CACHE_224 / f"{iid}.png").exists()]
