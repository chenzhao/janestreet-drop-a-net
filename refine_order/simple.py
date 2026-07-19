from __future__ import annotations

import time
from itertools import permutations
from pathlib import Path
from typing import Any

from data_io import finite, write_csv
from refine_order.ops import (
    apply_block_swap,
    apply_position_perm,
    apply_swap,
    apply_window_perm,
    build_position_jobs,
    iter_block_swaps,
    iter_front_swaps,
    parse_positions,
    swap_text,
)
from refine_order.state import batched, finish_simple_step, load_base, make_context, metric_row, order_text, write_base_and_summary, TopK


def search_one_front_swap(
    *,
    base_csv: Path,
    pieces_dir: Path,
    csv_path: Path,
    target_column: str,
    output_dir: Path,
    device_name: str,
    candidate_batch_size: int,
    row_batch_size: int,
    base_rank: str = "1",
    sample_rows: int = 0,
    sample_seed: int = 20260508,
    top_k: int = 1128,
) -> Path:
    started = time.time()
    output_dir.mkdir(parents=True, exist_ok=True)
    base = load_base(base_csv, base_rank)
    ctx = make_context(pieces_dir=pieces_dir, csv_path=csv_path, target_column=target_column, device_name=device_name, row_batch_size=row_batch_size, sample_seed=sample_seed, sample_rows=sample_rows)
    rows: list[dict[str, Any]] = []
    for batch_swaps in batched(iter_front_swaps(48), candidate_batch_size):
        front_orders = [apply_swap(base.front, swap) for swap in batch_swaps]
        metrics = ctx.eval_front(front_orders, base.back)
        for idx, swap in enumerate(batch_swaps):
            rows.append({"swap_i": swap[0] + 1, "swap_j": swap[1] + 1, "swap_pair": swap_text(swap), **metric_row(metrics, idx), "front_order": order_text(front_orders[idx]), "back_order": order_text(base.back)})
    return finish_simple_step(output_dir=output_dir, base=base, rows=rows, full_name="one_front_swap_mse.csv", top_name="top_one_front_swap_mse.csv", top_k=top_k, started=started, sort_key=lambda row: (float(row["mse"]), str(row["swap_pair"])))


def search_block_swap(
    *,
    base_csv: Path,
    pieces_dir: Path,
    csv_path: Path,
    target_column: str,
    output_dir: Path,
    device_name: str,
    candidate_batch_size: int,
    row_batch_size: int,
    base_rank: str = "1",
    max_distance: int = 47,
    sample_rows: int = 0,
    sample_seed: int = 20260508,
    top_k: int = 1000,
) -> Path:
    started = time.time()
    output_dir.mkdir(parents=True, exist_ok=True)
    base = load_base(base_csv, base_rank)
    ctx = make_context(pieces_dir=pieces_dir, csv_path=csv_path, target_column=target_column, device_name=device_name, row_batch_size=row_batch_size, sample_seed=sample_seed, sample_rows=sample_rows)
    rows: list[dict[str, Any]] = []
    for batch_swaps in batched(iter_block_swaps(48, max_distance), candidate_batch_size):
        front_orders, back_orders = zip(*(apply_block_swap(base.front, base.back, swap) for swap in batch_swaps), strict=True)
        metrics = ctx.eval_full(list(front_orders), list(back_orders))
        for idx, swap in enumerate(batch_swaps):
            rows.append({"swap_i": swap[0] + 1, "swap_j": swap[1] + 1, "distance": swap[1] - swap[0], "swap_pair": swap_text(swap), **metric_row(metrics, idx), "front_order": order_text(front_orders[idx]), "back_order": order_text(back_orders[idx])})
    return finish_simple_step(output_dir=output_dir, base=base, rows=rows, full_name="block_swap_mse.csv", top_name="top_block_swap_mse.csv", top_k=top_k, started=started, sort_key=lambda row: (float(row["mse"]), int(row["distance"]), str(row["swap_pair"])))


def search_position_perm(
    *,
    base_csv: Path,
    pieces_dir: Path,
    csv_path: Path,
    target_column: str,
    output_dir: Path,
    device_name: str,
    candidate_batch_size: int,
    row_batch_size: int,
    positions: str | list[int],
    mode: str = "front",
    base_rank: str = "1",
    sample_rows: int = 0,
    sample_seed: int = 20260508,
    top_k: int = 2000,
) -> Path:
    started = time.time()
    output_dir.mkdir(parents=True, exist_ok=True)
    base = load_base(base_csv, base_rank)
    ctx = make_context(pieces_dir=pieces_dir, csv_path=csv_path, target_column=target_column, device_name=device_name, row_batch_size=row_batch_size, sample_seed=sample_seed, sample_rows=sample_rows)
    positions_list = parse_positions(positions)
    jobs = build_position_jobs(mode, list(permutations(range(len(positions_list)))))
    rows: list[dict[str, Any]] = []
    for batch in batched(jobs, candidate_batch_size):
        front_orders, back_orders = zip(*(apply_position_perm(base.front, base.back, positions_list, front_perm, back_perm) for _mode, front_perm, back_perm in batch), strict=True)
        metrics = ctx.eval_full(list(front_orders), list(back_orders))
        for idx, (job_mode, front_perm, back_perm) in enumerate(batch):
            rows.append({"mode": job_mode, "positions": order_text(positions_list), "front_permutation_sources": " ".join(str(positions_list[item]) for item in front_perm), "back_permutation_sources": " ".join(str(positions_list[item]) for item in back_perm), **metric_row(metrics, idx), "front_order": order_text(front_orders[idx]), "back_order": order_text(back_orders[idx])})
    return finish_simple_step(output_dir=output_dir, base=base, rows=rows, full_name="suspicious_position_perm_mse.csv", top_name="top_suspicious_position_perm_mse.csv", top_k=top_k, started=started, sort_key=lambda row: (float(row["mse"]), str(row["mode"]), str(row["front_permutation_sources"]), str(row["back_permutation_sources"])))


def search_window_perm(
    *,
    base_csv: Path,
    pieces_dir: Path,
    csv_path: Path,
    target_column: str,
    output_dir: Path,
    device_name: str,
    candidate_batch_size: int,
    row_batch_size: int,
    window_length: int,
    base_rank: str = "1",
    sample_rows: int = 0,
    sample_seed: int = 20260508,
    top_k: int = 5000,
    important_threshold: float = 0.005,
) -> Path:
    started = time.time()
    output_dir.mkdir(parents=True, exist_ok=True)
    base = load_base(base_csv, base_rank)
    ctx = make_context(pieces_dir=pieces_dir, csv_path=csv_path, target_column=target_column, device_name=device_name, row_batch_size=row_batch_size, sample_seed=sample_seed, sample_rows=sample_rows)
    base_mse = float(base.row.get("mse", "nan"))
    top = TopK(top_k, ("perm_path",))
    important_rows: list[dict[str, Any]] = []
    batch_items: list[tuple[int, tuple[int, ...], list[int], list[int]]] = []
    identity = tuple(range(window_length))
    processed = 0

    def consume() -> None:
        nonlocal batch_items, processed
        if not batch_items:
            return
        starts, perms, fronts, backs = zip(*batch_items, strict=True)
        metrics = ctx.eval_full(list(fronts), list(backs))
        for idx, start in enumerate(starts):
            mse = finite(float(metrics["mse"][idx]))
            row = {"window_start": start + 1, "window_end": start + window_length, "window_length": window_length, "perm_path": f"L{start + 1}-L{start + window_length}:" + " ".join(str(start + item + 1) for item in perms[idx]), **metric_row(metrics, idx), "improvement_ratio": finite((base_mse - mse) / base_mse) if base_mse > 0 else 0.0, "front_order": order_text(fronts[idx]), "back_order": order_text(backs[idx])}
            top.add(row)
            if float(row["improvement_ratio"]) > important_threshold:
                important_rows.append(row)
        processed += len(batch_items)
        batch_items = []

    for start in range(0, len(base.front) - window_length + 1):
        for perm in permutations(range(window_length)):
            if perm != identity:
                batch_items.append((start, perm, apply_window_perm(base.front, start, perm), apply_window_perm(base.back, start, perm)))
                if len(batch_items) >= candidate_batch_size:
                    consume()
    consume()
    rows = top.rows()
    result = output_dir / "top_window_block_perm_mse.csv"
    write_csv(result, rows)
    important_rows.sort(key=lambda row: (float(row["mse"]), str(row["perm_path"])))
    write_csv(output_dir / "important_improvements.csv", important_rows)
    write_base_and_summary(output_dir, base, {"elapsed_seconds": time.time() - started, "processed": processed, "base": base.to_json(), "best": rows[:20]})
    return result
