from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F


PIECE_RE = re.compile(r"(\d+)")


@dataclass
class PieceBank:
    fronts: dict[int, tuple[torch.Tensor, torch.Tensor]]
    backs: dict[int, tuple[torch.Tensor, torch.Tensor]]
    output_weight: torch.Tensor
    output_bias: torch.Tensor


def piece_id(path: Path) -> int:
    match = PIECE_RE.search(path.stem)
    if match is None:
        raise ValueError(f"cannot parse piece id from {path}")
    return int(match.group(1))


def choose_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def setup_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def load_dataset(csv_path: Path, target_column: str) -> tuple[np.ndarray, np.ndarray]:
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        header = next(csv.reader(handle))
    feature_cols = [idx for idx, name in enumerate(header) if name.startswith("measurement_")]
    if len(feature_cols) != 48:
        raise ValueError(f"expected 48 measurement columns, found {len(feature_cols)}")
    if target_column not in header:
        raise ValueError(f"missing target column {target_column!r}")
    raw = np.loadtxt(csv_path, delimiter=",", skiprows=1, dtype=np.float32)
    raw = np.atleast_2d(raw)
    return raw[:, feature_cols].astype(np.float32), raw[:, header.index(target_column)].astype(np.float32)


def sample_dataset(
    features: np.ndarray,
    target: np.ndarray,
    sample_rows: int | None,
    sample_seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if sample_rows is None or sample_rows <= 0 or sample_rows >= features.shape[0]:
        return features, target
    rng = np.random.default_rng(sample_seed)
    indices = np.sort(rng.choice(features.shape[0], size=sample_rows, replace=False))
    return features[indices], target[indices]


def load_piece_bank(pieces_dir: Path, device: torch.device) -> PieceBank:
    fronts: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    backs: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    out_w: torch.Tensor | None = None
    out_b: torch.Tensor | None = None
    for path in sorted(pieces_dir.glob("piece_*.pth"), key=piece_id):
        state = torch.load(path, map_location="cpu")
        number = piece_id(path)
        weight = state["weight"].detach().to(device=device, dtype=torch.float32)
        bias = state["bias"].detach().to(device=device, dtype=torch.float32)
        if tuple(weight.shape) == (96, 48):
            fronts[number] = (weight, bias)
        elif tuple(weight.shape) == (48, 96):
            backs[number] = (weight, bias)
        elif tuple(weight.shape) == (1, 48):
            out_w = weight.reshape(48)
            out_b = bias.reshape(1)
    if out_w is None or out_b is None:
        raise ValueError("output layer piece not found")
    if len(fronts) != 48 or len(backs) != 48:
        raise ValueError(f"expected 48 fronts and 48 backs, got {len(fronts)} and {len(backs)}")
    return PieceBank(fronts=fronts, backs=backs, output_weight=out_w, output_bias=out_b)


def make_tables(bank: PieceBank, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    front_w = torch.empty(max(bank.fronts) + 1, 96, 48, device=device)
    front_b = torch.empty(max(bank.fronts) + 1, 96, device=device)
    back_w = torch.empty(max(bank.backs) + 1, 48, 96, device=device)
    back_b = torch.empty(max(bank.backs) + 1, 48, device=device)
    for item, (weight, bias) in bank.fronts.items():
        front_w[item] = weight
        front_b[item] = bias
    for item, (weight, bias) in bank.backs.items():
        back_w[item] = weight
        back_b[item] = bias
    return front_w, front_b, back_w, back_b


@torch.no_grad()
def evaluate_order(
    front_order: list[int],
    back_order: list[int],
    *,
    features: np.ndarray,
    target: np.ndarray,
    bank: PieceBank,
    tables: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    device: torch.device,
    row_batch_size: int,
) -> dict[str, float]:
    front_w, front_b, back_w, back_b = tables
    front = torch.tensor(front_order, device=device, dtype=torch.long)
    back = torch.tensor(back_order, device=device, dtype=torch.long)
    total = int(features.shape[0])
    acc_dtype = torch.float32 if device.type == "mps" else torch.float64
    sum_sq = torch.zeros((), device=device, dtype=acc_dtype)
    sum_abs = torch.zeros((), device=device, dtype=acc_dtype)
    max_abs = torch.zeros((), device=device, dtype=torch.float32)
    pred_sum = torch.zeros((), device=device, dtype=acc_dtype)
    pred_sq = torch.zeros((), device=device, dtype=acc_dtype)
    for start in range(0, total, row_batch_size):
        stop = min(total, start + row_batch_size)
        x = torch.from_numpy(features[start:stop]).to(device=device, dtype=torch.float32)
        y = torch.from_numpy(target[start:stop]).to(device=device, dtype=torch.float32)
        for layer in range(48):
            hidden = torch.relu(F.linear(x, front_w[front[layer]], front_b[front[layer]]))
            x = x + F.linear(hidden, back_w[back[layer]], back_b[back[layer]])
        pred = F.linear(x, bank.output_weight.reshape(1, 48), bank.output_bias).reshape(-1)
        residual = pred - y
        abs_residual = residual.abs()
        sum_sq += residual.square().sum(dtype=acc_dtype)
        sum_abs += abs_residual.sum(dtype=acc_dtype)
        max_abs = torch.maximum(max_abs, abs_residual.max())
        pred_sum += pred.sum(dtype=acc_dtype)
        pred_sq += pred.square().sum(dtype=acc_dtype)
    mse = float((sum_sq / total).detach().cpu())
    pred_mean = float((pred_sum / total).detach().cpu())
    pred_var = max(0.0, float((pred_sq / total).detach().cpu()) - pred_mean * pred_mean)
    return {
        "mse": mse,
        "rmse": math.sqrt(max(0.0, mse)),
        "mae": float((sum_abs / total).detach().cpu()),
        "max_abs_error": float(max_abs.detach().cpu()),
        "pred_mean": pred_mean,
        "pred_std": math.sqrt(pred_var),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sequence_row(name: str, metrics: dict[str, float], front: list[int], back: list[int]) -> dict[str, Any]:
    return {
        "step": name,
        **metrics,
        "front_order": " ".join(str(item) for item in front),
        "back_order": " ".join(str(item) for item in back),
    }


@torch.no_grad()
def evaluate_order_batch(
    front_orders: list[list[int]],
    back_orders: list[list[int]],
    *,
    features: np.ndarray,
    target: np.ndarray,
    bank: PieceBank,
    tables: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    device: torch.device,
    row_batch_size: int,
) -> dict[str, np.ndarray]:
    front_w, front_b, back_w, back_b = tables
    front_batch = torch.tensor(front_orders, device=device, dtype=torch.long)
    back_batch = torch.tensor(back_orders, device=device, dtype=torch.long)
    cand_count = int(front_batch.shape[0])
    total = int(features.shape[0])
    sum_sq = torch.zeros(cand_count, device=device, dtype=torch.float64)
    sum_abs = torch.zeros(cand_count, device=device, dtype=torch.float64)
    max_abs = torch.zeros(cand_count, device=device, dtype=torch.float32)
    pred_sum = torch.zeros(cand_count, device=device, dtype=torch.float64)
    pred_sq_sum = torch.zeros(cand_count, device=device, dtype=torch.float64)
    out_w = bank.output_weight.reshape(48).to(device=device, dtype=torch.float32)
    out_b = bank.output_bias.reshape(1).to(device=device, dtype=torch.float32)

    for start in range(0, total, row_batch_size):
        stop = min(total, start + row_batch_size)
        x0 = torch.from_numpy(features[start:stop]).to(device=device, dtype=torch.float32)
        y = torch.from_numpy(target[start:stop]).to(device=device, dtype=torch.float32).reshape(1, -1)
        x = x0.unsqueeze(0).expand(cand_count, -1, -1).contiguous()
        for layer in range(48):
            fw = front_w[front_batch[:, layer]]
            fb = front_b[front_batch[:, layer]]
            bw = back_w[back_batch[:, layer]]
            bb = back_b[back_batch[:, layer]]
            hidden = torch.relu(torch.einsum("crd,chd->crh", x, fw) + fb[:, None, :])
            update = torch.einsum("crh,cdh->crd", hidden, bw) + bb[:, None, :]
            x = x + update
        pred = torch.matmul(x, out_w) + out_b
        residual = pred - y
        abs_residual = residual.abs()
        sum_sq += residual.square().sum(dim=1, dtype=torch.float64)
        sum_abs += abs_residual.sum(dim=1, dtype=torch.float64)
        max_abs = torch.maximum(max_abs, abs_residual.max(dim=1).values)
        pred_sum += pred.sum(dim=1, dtype=torch.float64)
        pred_sq_sum += pred.square().sum(dim=1, dtype=torch.float64)

    mse = (sum_sq / max(1, total)).detach().cpu().numpy()
    mae = (sum_abs / max(1, total)).detach().cpu().numpy()
    pred_mean = (pred_sum / max(1, total)).detach().cpu().numpy()
    pred_var = (pred_sq_sum / max(1, total)).detach().cpu().numpy() - pred_mean * pred_mean
    pred_var = np.maximum(pred_var, 0.0)
    return {
        "mse": mse,
        "rmse": np.sqrt(np.maximum(mse, 0.0)),
        "mae": mae,
        "max_abs_error": max_abs.detach().cpu().numpy(),
        "pred_mean": pred_mean,
        "pred_std": np.sqrt(pred_var),
    }


def metrics_at(metrics: dict[str, np.ndarray], idx: int) -> dict[str, float]:
    return {
        "mse": float(metrics["mse"][idx]),
        "rmse": float(metrics["rmse"][idx]),
        "mae": float(metrics["mae"][idx]),
        "max_abs_error": float(metrics["max_abs_error"][idx]),
        "pred_mean": float(metrics["pred_mean"][idx]),
        "pred_std": float(metrics["pred_std"][idx]),
    }
