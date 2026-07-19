from __future__ import annotations

import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch


PIECE_RE = re.compile(r"(\d+)")


@dataclass(frozen=True)
class PieceBank:
    fronts: dict[int, tuple[torch.Tensor, torch.Tensor]]
    backs: dict[int, tuple[torch.Tensor, torch.Tensor]]
    output_weight: torch.Tensor
    output_bias: torch.Tensor
    output_piece: int


def finite(value: float, default: float = 0.0) -> float:
    value = float(value)
    if not math.isfinite(value):
        return default
    return value


def piece_number(value: str | int | Path) -> int:
    if isinstance(value, int):
        return value
    match = PIECE_RE.search(Path(str(value).strip()).stem)
    if match is None:
        raise ValueError(f"cannot parse piece id from {value!r}")
    return int(match.group(1))


def parse_number_list(value: Any) -> list[int]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [piece_number(item) for item in value]
    text = str(value).strip()
    if not text:
        return []
    if text.startswith("["):
        loaded = json.loads(text)
        if not isinstance(loaded, list):
            raise ValueError(f"expected list in {text!r}")
        return [piece_number(item) for item in loaded]
    normalized = text.replace(",", " ").replace(";", " ").replace("|", " ")
    return [piece_number(item) for item in normalized.split() if item.strip()]


def choose_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def load_dataset(
    csv_path: Path,
    target_column: str,
    sample_rows: int | None = None,
    sample_seed: int = 20260508,
) -> tuple[np.ndarray, np.ndarray]:
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        header = next(csv.reader(handle), None)
    if not header:
        raise ValueError(f"{csv_path} is empty")

    feature_indices = [idx for idx, name in enumerate(header) if name.startswith("measurement_")]
    if len(feature_indices) != 48:
        raise ValueError(f"expected 48 measurement_* columns in {csv_path}, found {len(feature_indices)}")
    if target_column not in header:
        raise ValueError(f"target column {target_column!r} not found in {csv_path}")

    raw = np.loadtxt(csv_path, delimiter=",", skiprows=1, dtype=np.float32)
    raw = np.atleast_2d(raw)
    features = raw[:, feature_indices].astype(np.float32, copy=False)
    target = raw[:, header.index(target_column)].astype(np.float32, copy=False)

    if sample_rows is None or sample_rows <= 0 or sample_rows >= features.shape[0]:
        return features, target
    rng = np.random.default_rng(sample_seed)
    indices = np.sort(rng.choice(features.shape[0], size=sample_rows, replace=False))
    return features[indices], target[indices]


def load_piece_bank(pieces_dir: Path, device: torch.device) -> PieceBank:
    fronts: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    backs: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    output_weight: torch.Tensor | None = None
    output_bias: torch.Tensor | None = None
    output_piece: int | None = None

    for path in sorted(pieces_dir.glob("piece_*.pth"), key=piece_number):
        state = torch.load(path, map_location="cpu")
        if not isinstance(state, dict) or "weight" not in state or "bias" not in state:
            raise ValueError(f"{path} is not a linear-layer state_dict")
        number = piece_number(path)
        weight = state["weight"].detach().to(device=device, dtype=torch.float32)
        bias = state["bias"].detach().to(device=device, dtype=torch.float32)
        if tuple(weight.shape) == (96, 48) and bias.numel() == 96:
            fronts[number] = (weight, bias)
        elif tuple(weight.shape) == (48, 96) and bias.numel() == 48:
            backs[number] = (weight, bias)
        elif tuple(weight.shape) == (1, 48) and bias.numel() == 1:
            if output_weight is not None:
                raise ValueError(f"found multiple output pieces, including piece_{output_piece} and piece_{number}")
            output_weight = weight.reshape(-1)
            output_bias = bias.reshape(1)
            output_piece = number

    if output_weight is None or output_bias is None or output_piece is None:
        raise ValueError(f"could not find the LastLayer piece in {pieces_dir}")
    if len(fronts) != 48 or len(backs) != 48:
        raise ValueError(f"expected 48 fronts and 48 backs, got {len(fronts)} and {len(backs)}")
    return PieceBank(fronts, backs, output_weight, output_bias, output_piece)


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


def json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return finite(float(value))
    raise TypeError(type(value).__name__)
