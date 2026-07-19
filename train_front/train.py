#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train_front.assignment import probability_rows
from train_front.data import load_piece_bank, resolve_back_order, set_fast_flags, split_train_val
from train_front.model import SoftPermutationFrontNet
from train_front.trainer import estimate_policy_marginals, train_policy
from data_io import choose_device, json_default, load_dataset, write_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train front soft permutation with fixed recovered back order.")
    parser.add_argument("--mode", choices=("policy",), default="policy")
    parser.add_argument("--back-order", default=None)
    parser.add_argument("--back-order-json", type=Path, default=None)
    parser.add_argument("--pieces-dir", type=Path, default=Path("pieces"))
    parser.add_argument("--csv-path", type=Path, default=Path("historical_data.csv"))
    parser.add_argument("--target-column", choices=("pred", "true"), default="pred")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--row-count", type=int, default=0)
    parser.add_argument("--row-seed", type=int, default=20260508)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=20260508)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--epochs", type=int, default=900)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.999)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=10.0)
    parser.add_argument("--patience", type=int, default=400)
    parser.add_argument("--min-delta", type=float, default=1e-8)
    parser.add_argument("--restore-best", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--init-noise", type=float, default=1e-3)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--min-temperature", type=float, default=0.05)
    parser.add_argument("--temperature-decay", type=float, default=0.999)
    parser.add_argument("--policy-samples-per-batch", type=int, default=4)
    parser.add_argument("--policy-eval-samples", type=int, default=512)
    parser.add_argument("--policy-baseline-beta", type=float, default=0.95)
    parser.add_argument("--policy-entropy-bonus", type=float, default=1e-3)
    return parser.parse_args()


def main() -> None:
    started = time.time()
    args = parse_args()
    if args.back_order is None and args.back_order_json is None:
        raise ValueError("provide --back-order or --back-order-json")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = choose_device(args.device)
    set_fast_flags(device)
    back_order = resolve_back_order(args)
    bank = load_piece_bank(args.pieces_dir, back_order, device)
    features_np, target_np = load_dataset(args.csv_path, args.target_column, args.row_count, args.row_seed)
    x = torch.from_numpy(features_np).to(device=device, dtype=torch.float32)
    y = torch.from_numpy(target_np).to(device=device, dtype=torch.float32)
    train_set, val_set = split_train_val(x, y, val_fraction=args.val_fraction, seed=args.seed)
    model = SoftPermutationFrontNet(bank, init_noise=args.init_noise, seed=args.seed).to(device)

    print(
        f"[config] mode=policy rows={len(x)} train={len(train_set)} val={0 if val_set is None else len(val_set)} "
        f"target={args.target_column} device={device.type} output_piece={bank.output_piece} "
        f"epochs={args.epochs} batch={args.batch_size}",
        flush=True,
    )

    log_rows, training_summary = train_policy(model, train_set, val_set, args)
    final_probs = estimate_policy_marginals(model, args.policy_eval_samples, training_summary["final_temperature"]).detach()
    all_rows, top_rows, assignment_rows = probability_rows(model=model, probs=final_probs, top_k=args.top_k)
    assigned_front_order = [int(row["assigned_front_piece"]) for row in assignment_rows]
    stats = model.matrix_stats(final_probs)
    summary = {
        "source": "train_front/train.py",
        "mode": "policy",
        "elapsed_seconds": time.time() - started,
        "target_column": args.target_column,
        "rows": int(len(x)),
        "train_rows": int(len(train_set)),
        "val_rows": int(0 if val_set is None else len(val_set)),
        "device": device.type,
        "output_piece": int(bank.output_piece),
        "front_ids": [int(item) for item in model.front_ids],
        "back_order": [int(item) for item in model.back_ids],
        "assigned_front_order": assigned_front_order,
        "probability_stats": stats,
        **training_summary,
    }

    write_csv(args.output_dir / "train_log.csv", log_rows)
    write_csv(args.output_dir / "probability_all.csv", all_rows)
    write_csv(args.output_dir / "probability_topk.csv", top_rows)
    write_csv(args.output_dir / "assignment.csv", assignment_rows)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=json_default) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, default=json_default), flush=True)


if __name__ == "__main__":
    main()
