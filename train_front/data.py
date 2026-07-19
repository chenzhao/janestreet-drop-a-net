from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import TensorDataset


FRONT_SHAPE = (96, 48)
BACK_SHAPE = (48, 96)
OUTPUT_SHAPE = (1, 48)
PIECE_RE = re.compile(r"(\d+)")


@dataclass(frozen=True)
class PieceBank:
    front_ids: list[int]
    front_weight: torch.Tensor
    front_bias: torch.Tensor
    back_ids: list[int]
    back_weight: torch.Tensor
    back_bias: torch.Tensor
    output_piece: int
    output_weight: torch.Tensor
    output_bias: torch.Tensor


def piece_number(value: str | int | Path) -> int:
    if isinstance(value, int):
        return value
    match = PIECE_RE.search(Path(str(value).strip()).stem)
    if match is None:
        raise ValueError(f"cannot parse piece id from {value!r}")
    return int(match.group(1))


def parse_piece_ids(value: Any) -> list[int]:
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
            raise ValueError(f"expected JSON list in {text!r}")
        return [piece_number(item) for item in loaded]
    normalized = text.replace(",", " ").replace(";", " ").replace("|", " ")
    return [piece_number(item) for item in normalized.split() if item.strip()]


def read_back_order_json(path: Path) -> list[int]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return [piece_number(item) for item in payload]
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must be a JSON list or object")
    for key in ("front_to_back_piece_ids", "back_order", "back_pieces", "back_sequence"):
        if key in payload:
            return parse_piece_ids(payload[key])
    raise ValueError(f"{path} does not contain a recognizable back order")


def resolve_back_order(args: argparse.Namespace) -> list[int]:
    back_order = read_back_order_json(args.back_order_json) if args.back_order_json else parse_piece_ids(args.back_order)
    if len(back_order) != 48:
        raise ValueError(f"expected 48 back pieces, got {len(back_order)}")
    if len(set(back_order)) != 48:
        raise ValueError("back order contains duplicate pieces")
    return back_order


def load_piece_bank(pieces_dir: Path, back_order: list[int], device: torch.device) -> PieceBank:
    fronts: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    backs: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    output_piece: int | None = None
    output_weight: torch.Tensor | None = None
    output_bias: torch.Tensor | None = None

    for path in sorted(pieces_dir.glob("piece_*.pth"), key=piece_number):
        state = torch.load(path, map_location="cpu")
        if not isinstance(state, dict) or "weight" not in state or "bias" not in state:
            raise ValueError(f"{path} is not a linear-layer state_dict")
        number = piece_number(path)
        weight = state["weight"].detach().to(device=device, dtype=torch.float32)
        bias = state["bias"].detach().to(device=device, dtype=torch.float32)
        if tuple(weight.shape) == FRONT_SHAPE and bias.numel() == FRONT_SHAPE[0]:
            fronts[number] = (weight, bias)
        elif tuple(weight.shape) == BACK_SHAPE and bias.numel() == BACK_SHAPE[0]:
            backs[number] = (weight, bias)
        elif tuple(weight.shape) == OUTPUT_SHAPE and bias.numel() == 1:
            if output_piece is not None:
                raise ValueError(f"found multiple output pieces: piece_{output_piece} and piece_{number}")
            output_piece = number
            output_weight = weight.reshape(1, 48)
            output_bias = bias.reshape(1)

    if len(fronts) != 48 or len(backs) != 48:
        raise ValueError(f"expected 48 front and 48 back pieces, got {len(fronts)} and {len(backs)}")
    if output_piece is None or output_weight is None or output_bias is None:
        raise ValueError(f"could not find output layer shaped {OUTPUT_SHAPE} in {pieces_dir}")
    missing_back = [piece for piece in back_order if piece not in backs]
    if missing_back:
        raise ValueError(f"back order contains non-back pieces: {missing_back}")

    front_ids = sorted(fronts)
    return PieceBank(
        front_ids=front_ids,
        front_weight=torch.stack([fronts[piece][0] for piece in front_ids]),
        front_bias=torch.stack([fronts[piece][1] for piece in front_ids]),
        back_ids=list(back_order),
        back_weight=torch.stack([backs[piece][0] for piece in back_order]),
        back_bias=torch.stack([backs[piece][1] for piece in back_order]),
        output_piece=output_piece,
        output_weight=output_weight,
        output_bias=output_bias,
    )


def set_fast_flags(device: torch.device) -> None:
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def split_train_val(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    val_fraction: float,
    seed: int,
) -> tuple[TensorDataset, TensorDataset | None]:
    if val_fraction <= 0.0 or len(x) < 2:
        return TensorDataset(x, y), None
    val_count = max(1, min(len(x) - 1, int(round(len(x) * val_fraction))))
    generator = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(len(x), generator=generator)
    val_idx = perm[:val_count].to(x.device)
    train_idx = perm[val_count:].to(x.device)
    return TensorDataset(x[train_idx], y[train_idx]), TensorDataset(x[val_idx], y[val_idx])
