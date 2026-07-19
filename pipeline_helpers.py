from __future__ import annotations

import csv
import os
import subprocess
import sys
from pathlib import Path

from network import choose_device, evaluate_order, load_dataset, load_piece_bank, make_tables, sequence_row, setup_device, write_csv


ROOT = Path(__file__).resolve().parent


def run(cmd: list[str], *, cwd: Path = ROOT) -> None:
    print("[run] " + " ".join(cmd), flush=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    subprocess.run(cmd, cwd=cwd, check=True, env=env)


def read_best(csv_path: Path) -> dict[str, str]:
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"{csv_path} has no rows")
    rows.sort(key=lambda row: float(row["mse"]))
    return rows[0]


def row_orders(row: dict[str, str]) -> tuple[list[int], list[int]]:
    front = [int(item) for item in row["front_order"].replace(",", " ").split()]
    back = [int(item) for item in row["back_order"].replace(",", " ").split()]
    return front, back


def write_single_sequence(path: Path, *, name: str, metrics: dict[str, float], front: list[int], back: list[int]) -> None:
    row = {"candidate_name": name, "rank_by_mse": 1, **sequence_row(name, metrics, front, back)}
    write_csv(path, [row])


def evaluate_sequence(
    *,
    pieces_dir: Path,
    csv_path: Path,
    target_column: str,
    device_name: str,
    row_batch_size: int,
    front: list[int],
    back: list[int],
) -> dict[str, float]:
    device = choose_device(device_name)
    setup_device(device)
    features, target = load_dataset(csv_path, target_column)
    bank = load_piece_bank(pieces_dir, device)
    tables = make_tables(bank, device)
    return evaluate_order(front, back, features=features, target=target, bank=bank, tables=tables, device=device, row_batch_size=row_batch_size)


def derive_front_positions(one_swap_csv: Path, *, max_positions: int = 6, scan_rows: int = 12) -> list[int]:
    with one_swap_csv.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    rows.sort(key=lambda row: float(row["mse"]))
    selected: list[int] = []
    for row in rows[:scan_rows]:
        for key in ("swap_i", "swap_j"):
            pos = int(row[key])
            if pos not in selected and len(selected) < max_positions:
                selected.append(pos)
        if len(selected) >= max_positions:
            break
    if len(selected) < max_positions:
        counts: dict[int, int] = {}
        for row in rows[: max(50, scan_rows)]:
            counts[int(row["swap_i"])] = counts.get(int(row["swap_i"]), 0) + 1
            counts[int(row["swap_j"])] = counts.get(int(row["swap_j"]), 0) + 1
        for pos, _count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
            if pos not in selected:
                selected.append(pos)
            if len(selected) >= max_positions:
                break
    selected.sort()
    print(f"[derive] front positions from one-swap top rows: {selected}", flush=True)
    return selected


def run_policy_training(
    *,
    back_json: Path,
    front_dir: Path,
    pieces_dir: Path,
    csv_path: Path,
    target_column: str,
    device: str,
    epochs: int,
    policy_batch_size: int,
    row_batch_size: int,
    policy_eval_samples: int,
) -> None:
    run(
        [
            sys.executable,
            "train_front/train.py",
            "--mode",
            "policy",
            "--back-order-json",
            str(back_json),
            "--pieces-dir",
            str(pieces_dir),
            "--csv-path",
            str(csv_path),
            "--target-column",
            target_column,
            "--output-dir",
            str(front_dir),
            "--device",
            device,
            "--epochs",
            str(epochs),
            "--batch-size",
            str(policy_batch_size),
            "--eval-batch-size",
            str(row_batch_size),
            "--policy-eval-samples",
            str(policy_eval_samples),
        ],
    )
