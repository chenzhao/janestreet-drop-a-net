from __future__ import annotations

from typing import Any

import numpy as np
import torch


def make_front_tables(bank: Any, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    max_id = max(bank.fronts)
    weights = torch.empty(max_id + 1, 96, 48, device=device, dtype=torch.float32)
    biases = torch.empty(max_id + 1, 96, device=device, dtype=torch.float32)
    for piece_id, (weight, bias) in bank.fronts.items():
        weights[piece_id] = weight.to(device=device, dtype=torch.float32)
        biases[piece_id] = bias.to(device=device, dtype=torch.float32)
    return weights, biases


def make_back_tables(bank: Any, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    max_id = max(bank.backs)
    weights = torch.empty(max_id + 1, 48, 96, device=device, dtype=torch.float32)
    biases = torch.empty(max_id + 1, 48, device=device, dtype=torch.float32)
    for piece_id, (weight, bias) in bank.backs.items():
        weights[piece_id] = weight.to(device=device, dtype=torch.float32)
        biases[piece_id] = bias.to(device=device, dtype=torch.float32)
    return weights, biases


def make_fixed_back_tables(bank: Any, back_order: list[int], device: torch.device) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    weights = []
    biases = []
    for piece_id in back_order:
        weight, bias = bank.backs[piece_id]
        weights.append(weight.to(device=device, dtype=torch.float32))
        biases.append(bias.to(device=device, dtype=torch.float32))
    return weights, biases


@torch.no_grad()
def evaluate_front_orders(
    *,
    order_batch: torch.Tensor,
    front_w_table: torch.Tensor,
    front_b_table: torch.Tensor,
    back_weights: list[torch.Tensor],
    back_biases: list[torch.Tensor],
    output_weight: torch.Tensor,
    output_bias: torch.Tensor,
    features: np.ndarray,
    target: np.ndarray,
    device: torch.device,
    row_batch_size: int,
) -> dict[str, np.ndarray]:
    cand_count = int(order_batch.shape[0])
    total = int(features.shape[0])
    sum_sq = torch.zeros(cand_count, device=device, dtype=torch.float64)
    sum_abs = torch.zeros(cand_count, device=device, dtype=torch.float64)
    max_abs = torch.zeros(cand_count, device=device, dtype=torch.float32)
    pred_sum = torch.zeros(cand_count, device=device, dtype=torch.float64)
    pred_sq_sum = torch.zeros(cand_count, device=device, dtype=torch.float64)
    out_w = output_weight.reshape(48).to(device=device, dtype=torch.float32)
    out_b = output_bias.reshape(1).to(device=device, dtype=torch.float32)

    for start in range(0, total, row_batch_size):
        stop = min(total, start + row_batch_size)
        x0 = torch.from_numpy(features[start:stop]).to(device=device, dtype=torch.float32)
        y = torch.from_numpy(target[start:stop]).to(device=device, dtype=torch.float32).reshape(1, -1)
        x = x0.unsqueeze(0).expand(cand_count, -1, -1).contiguous()
        for layer in range(48):
            fw = front_w_table[order_batch[:, layer]]
            fb = front_b_table[order_batch[:, layer]]
            hidden = torch.relu(torch.einsum("crd,chd->crh", x, fw) + fb[:, None, :])
            update = torch.matmul(hidden, back_weights[layer].T) + back_biases[layer]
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


@torch.no_grad()
def evaluate_orders(
    *,
    front_batch: torch.Tensor,
    back_batch: torch.Tensor,
    front_w_table: torch.Tensor,
    front_b_table: torch.Tensor,
    back_w_table: torch.Tensor,
    back_b_table: torch.Tensor,
    output_weight: torch.Tensor,
    output_bias: torch.Tensor,
    features: np.ndarray,
    target: np.ndarray,
    device: torch.device,
    row_batch_size: int,
) -> dict[str, np.ndarray]:
    cand_count = int(front_batch.shape[0])
    total = int(features.shape[0])
    sum_sq = torch.zeros(cand_count, device=device, dtype=torch.float64)
    sum_abs = torch.zeros(cand_count, device=device, dtype=torch.float64)
    max_abs = torch.zeros(cand_count, device=device, dtype=torch.float32)
    pred_sum = torch.zeros(cand_count, device=device, dtype=torch.float64)
    pred_sq_sum = torch.zeros(cand_count, device=device, dtype=torch.float64)
    out_w = output_weight.reshape(48).to(device=device, dtype=torch.float32)
    out_b = output_bias.reshape(1).to(device=device, dtype=torch.float32)

    for start in range(0, total, row_batch_size):
        stop = min(total, start + row_batch_size)
        x0 = torch.from_numpy(features[start:stop]).to(device=device, dtype=torch.float32)
        y = torch.from_numpy(target[start:stop]).to(device=device, dtype=torch.float32).reshape(1, -1)
        x = x0.unsqueeze(0).expand(cand_count, -1, -1).contiguous()
        for layer in range(48):
            fw = front_w_table[front_batch[:, layer]]
            fb = front_b_table[front_batch[:, layer]]
            bw = back_w_table[back_batch[:, layer]]
            bb = back_b_table[back_batch[:, layer]]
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
