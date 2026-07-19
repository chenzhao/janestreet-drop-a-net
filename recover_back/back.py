from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch


EPS = 1e-12


@dataclass(frozen=True)
class Piece:
    piece_id: int
    weight: torch.Tensor
    bias: torch.Tensor


@dataclass(frozen=True)
class PickTrace:
    layer_from_back: int
    recovered_layer: int
    picked_piece_id: int
    immediate_distance: float
    suffix_score: float
    tie_pool_piece_ids: list[int]


@dataclass(frozen=True)
class Metrics:
    piece_ids: list[int]
    angle_dist: np.ndarray
    wout_abs_angle_deg: np.ndarray


def piece_id(path: Path) -> int:
    return int(path.stem.split("_")[-1])


def load_pieces(pieces_dir: Path) -> list[Piece]:
    pieces = []
    for path in sorted(pieces_dir.glob("piece_*.pth"), key=piece_id):
        state = torch.load(path, map_location="cpu")
        pieces.append(Piece(piece_id(path), state["weight"].float().cpu(), state["bias"].float().cpu()))
    return pieces


def split_pieces(pieces_dir: Path) -> tuple[list[int], list[int], int]:
    fronts: list[int] = []
    backs: list[int] = []
    output = -1
    for piece in load_pieces(pieces_dir):
        if tuple(piece.weight.shape) == (96, 48) and piece.bias.numel() == 96:
            fronts.append(piece.piece_id)
        elif tuple(piece.weight.shape) == (48, 96) and piece.bias.numel() == 48:
            backs.append(piece.piece_id)
        elif tuple(piece.weight.shape) == (1, 48) and piece.bias.numel() == 1:
            output = piece.piece_id
    if len(fronts) != 48 or len(backs) != 48 or output < 0:
        raise ValueError(f"bad piece split: fronts={len(fronts)} backs={len(backs)} output={output}")
    return sorted(fronts), sorted(backs), output


def classify_pieces(pieces: list[Piece]) -> tuple[list[Piece], list[Piece], Piece]:
    output = [piece for piece in pieces if tuple(piece.weight.shape) == (1, 48) and piece.bias.numel() == 1]
    fronts = [piece for piece in pieces if tuple(piece.weight.shape) == (96, 48) and piece.bias.numel() == 96]
    backs = [piece for piece in pieces if tuple(piece.weight.shape) == (48, 96) and piece.bias.numel() == 48]
    if len(fronts) != 48 or len(backs) != 48 or len(output) != 1:
        raise ValueError(f"bad piece split: fronts={len(fronts)} backs={len(backs)} outputs={len(output)}")
    return fronts, backs, output[0]


def unit(vec: torch.Tensor) -> torch.Tensor:
    vec = vec.reshape(-1).float()
    return vec / vec.norm().clamp_min(EPS)


def abs_cos_distance(a: torch.Tensor, b: torch.Tensor) -> float:
    return 1.0 - abs(float(torch.dot(unit(a), unit(b)).clamp(-1.0, 1.0)))


def suffix_score(
    candidate: torch.Tensor,
    anchors: list[tuple[str, torch.Tensor]],
    context: int,
    decay: float,
) -> tuple[float, list[float]]:
    used = anchors[:context]
    weights = [decay**idx for idx in range(len(used))]
    distances = [abs_cos_distance(candidate, anchor_vec) for _name, anchor_vec in used]
    return sum(w * d for w, d in zip(weights, distances, strict=True)) / sum(weights), distances


def suffix_anchor_back_to_front(
    backs: list[Piece],
    last: Piece,
    *,
    tie_margin: float = 0.03,
    tie_top_k: int = 8,
    context: int = 5,
    decay: float = 0.75,
) -> tuple[list[int], list[PickTrace]]:
    vectors = {piece.piece_id: unit(piece.bias) for piece in backs}
    remaining = set(vectors)
    anchors: list[tuple[str, torch.Tensor]] = [("w_out", unit(last.weight.reshape(-1)))]
    order_back_to_front: list[int] = []
    trace: list[PickTrace] = []
    total_layers = len(backs)
    for layer_from_back in range(1, total_layers + 1):
        immediate = sorted((abs_cos_distance(vectors[item], anchors[0][1]), item) for item in remaining)
        best_distance = immediate[0][0]
        pool = [item for distance, item in immediate[:tie_top_k] if distance <= best_distance + tie_margin]
        if not pool:
            pool = [immediate[0][1]]
        scored = []
        for item in pool:
            score, _distances = suffix_score(vectors[item], anchors, context, decay)
            scored.append((score, abs_cos_distance(vectors[item], anchors[0][1]), item))
        score, immediate_distance, picked = sorted(scored)[0]
        order_back_to_front.append(picked)
        trace.append(
            PickTrace(
                layer_from_back=layer_from_back,
                recovered_layer=total_layers - layer_from_back + 1,
                picked_piece_id=picked,
                immediate_distance=immediate_distance,
                suffix_score=score,
                tie_pool_piece_ids=pool,
            )
        )
        anchors.insert(0, (f"piece_{picked}", vectors[picked]))
        remaining.remove(picked)
    return order_back_to_front, trace


def build_metrics(backs: list[Piece], last: Piece) -> Metrics:
    piece_ids = [piece.piece_id for piece in backs]
    biases = torch.stack([piece.bias.reshape(-1).float().cpu() for piece in backs])
    unit_biases = biases / biases.norm(dim=1, keepdim=True).clamp_min(EPS)
    cos = (unit_biases @ unit_biases.T).clamp(-1.0, 1.0).numpy()
    angle_dist = 1.0 - np.abs(cos)
    wout = unit(last.weight.reshape(-1))
    wout_abs = np.abs((unit_biases @ wout).clamp(-1.0, 1.0).numpy())
    wout_abs_angle_deg = np.degrees(np.arccos(np.clip(wout_abs, 0.0, 1.0)))
    return Metrics(piece_ids=piece_ids, angle_dist=angle_dist, wout_abs_angle_deg=wout_abs_angle_deg)


def auto_scales(matrix: np.ndarray) -> dict[str, float]:
    offdiag = matrix[~np.eye(matrix.shape[0], dtype=bool)]
    q05, q95 = np.quantile(offdiag, [0.05, 0.95])
    distance_range = max(float(q95 - q05), 1e-6)
    return {
        "distance_range": distance_range,
        "violation_scale": max(0.03, 0.08 * distance_range),
        "jump_tolerance": max(0.04, 0.08 * distance_range),
        "jump_scale": max(0.025, 0.05 * distance_range),
    }


def severity(values: np.ndarray, scale: float) -> np.ndarray:
    return 1.0 - np.exp(-np.maximum(values, 0.0) / max(scale, EPS))


def side_losses(distances: np.ndarray, near_decay: float, scales: dict[str, float]) -> dict[str, tuple[float, float]]:
    m = len(distances)
    out = {"mono": (0.0, 0.0), "local": (0.0, 0.0), "jump": (0.0, 0.0)}
    if m < 2:
        return out
    near_weights = near_decay ** np.arange(m - 1, dtype=np.float64)
    local = severity(np.maximum(0.0, distances[:-1] - distances[1:]), scales["violation_scale"])
    out["local"] = (float(np.sum(near_weights * local)), float(np.sum(near_weights)))
    jump = severity(np.maximum(0.0, np.abs(np.diff(distances)) - scales["jump_tolerance"]), scales["jump_scale"])
    out["jump"] = (float(np.sum(near_weights * jump)), float(np.sum(near_weights)))
    left, right = np.triu_indices(m, k=1)
    violations = np.maximum(0.0, distances[left] - distances[right])
    spans = np.maximum(1, right - left)
    weights = (near_decay**left) / np.sqrt(spans)
    mono = severity(violations, scales["violation_scale"])
    out["mono"] = (float(np.sum(weights * mono)), float(np.sum(weights)))
    return out


def smoothness_score(matrix: np.ndarray, order_indices: list[int], exclude_prefix: int = 1) -> float:
    mat = matrix[np.ix_(order_indices, order_indices)]
    scales = auto_scales(matrix)
    coefficients: list[float] = []
    for layer_index in range(mat.shape[0]):
        if layer_index < exclude_prefix:
            continue
        components = {"mono": [0.0, 0.0], "local": [0.0, 0.0], "jump": [0.0, 0.0]}
        for side in (mat[layer_index, exclude_prefix:layer_index][::-1], mat[layer_index, layer_index + 1 :]):
            for name, (num, den) in side_losses(side, 0.82, scales).items():
                components[name][0] += num
                components[name][1] += den
        losses = {name: (num / den if den > 0 else 0.0) for name, (num, den) in components.items()}
        total_loss = (0.45 * losses["mono"] + 0.35 * losses["local"] + 0.20 * losses["jump"])
        coefficients.append(max(0.0, min(1.0, 1.0 - total_loss)))
    if not coefficients:
        return 1.0
    arr = np.asarray(coefficients, dtype=np.float64)
    return float(0.70 * np.mean(arr) + 0.20 * np.quantile(arr, 0.10) + 0.10 * np.min(arr))


def pearson_score(values: np.ndarray, order_indices: list[int], *, target: float = -0.787, tolerance: float = 0.08) -> float:
    arr = np.asarray(values, dtype=np.float64)[np.asarray(order_indices, dtype=np.int64)]
    layers = np.arange(1, len(arr) + 1, dtype=np.float64)
    if len(arr) < 2 or np.std(arr) < EPS:
        corr = 0.0
    else:
        corr = float(np.corrcoef(layers, arr)[0, 1])
    delta = (corr - target) / max(tolerance, EPS)
    return float(np.exp(-0.5 * delta * delta))


def global_objective(order_indices: list[int], metrics: Metrics) -> float:
    smooth = smoothness_score(metrics.angle_dist, order_indices)
    pearson = pearson_score(metrics.wout_abs_angle_deg, order_indices)
    return 0.45 * smooth + 0.55 * pearson


def polish_front_to_back(order_indices: list[int], metrics: Metrics, rounds: int = 8) -> tuple[list[int], list[dict[str, Any]]]:
    current = list(order_indices)
    fixed_tail = current[-1]
    current_score = global_objective(current, metrics)
    trace: list[dict[str, Any]] = [{"round": 0, "event": "initial", "score": current_score}]
    n = len(current)
    for round_idx in range(1, rounds + 1):
        best_score = current_score
        best_order: list[int] | None = None
        best_event = ""
        for source in range(n - 1):
            for target in range(n - 1):
                if source == target:
                    continue
                candidate = current[:]
                item = candidate.pop(source)
                candidate.insert(target, item)
                if candidate[-1] != fixed_tail:
                    continue
                score = global_objective(candidate, metrics)
                if score > best_score + 1e-12:
                    best_score = score
                    best_order = candidate
                    best_event = f"insert {source + 1}->{target + 1}"
        for left in range(n - 2):
            candidate = current[:]
            candidate[left], candidate[left + 1] = candidate[left + 1], candidate[left]
            score = global_objective(candidate, metrics)
            if score > best_score + 1e-12:
                best_score = score
                best_order = candidate
                best_event = f"swap {left + 1}<->{left + 2}"
        if best_order is None:
            trace.append({"round": round_idx, "event": "converged", "score": current_score})
            break
        current = best_order
        current_score = best_score
        trace.append({"round": round_idx, "event": best_event, "score": current_score})
    return current, trace


def recover_back_order(pieces_dir: Path) -> list[int]:
    """Recover the first-stage back order from pieces only.

    This intentionally returns the bias-geometry order used as the frozen back
    chain for front-policy training.  Later MSE search may rotate/move whole
    blocks if the data supports it.
    """

    pieces = load_pieces(pieces_dir)
    _fronts, backs, last = classify_pieces(pieces)
    metrics = build_metrics(backs, last)
    piece_to_index = {item: idx for idx, item in enumerate(metrics.piece_ids)}
    back_to_front, _trace = suffix_anchor_back_to_front(backs, last)
    front_to_back_indices = [piece_to_index[item] for item in reversed(back_to_front)]
    polished_indices, _polish_trace = polish_front_to_back(front_to_back_indices, metrics)
    return [metrics.piece_ids[idx] for idx in polished_indices]


def front_swap(front: list[int], i: int, j: int) -> list[int]:
    out = list(front)
    out[i], out[j] = out[j], out[i]
    return out


def block_move(front: list[int], back: list[int], source: int, target: int) -> tuple[list[int], list[int]]:
    out_front = list(front)
    out_back = list(back)
    front_value = out_front.pop(source)
    back_value = out_back.pop(source)
    out_front.insert(target, front_value)
    out_back.insert(target, back_value)
    return out_front, out_back
