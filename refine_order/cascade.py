from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Iterator

from data_io import finite, write_csv
from refine_order.ops import apply_move, apply_perm, apply_swap, iter_front_swaps, iter_moves, iter_unique_two_swap_perms, move_text, swap_text
from refine_order.state import BaseOrder, SearchContext, TopK, load_base, make_context, order_text, parse_stages, stage_name, write_base_and_summary


def run_front_cascade(
    *,
    ctx: SearchContext,
    base: BaseOrder,
    candidates: Iterator[tuple[list[int], dict[str, Any]]],
    stages: tuple[int, ...],
    top_k: int,
    pass_margin: float,
    batch_size: int,
    final_sort: tuple[str, ...],
) -> tuple[list[dict[str, Any]], dict[int, list[dict[str, Any]]], dict[int, float], int]:
    base_mses = {stage: finite(float(ctx.eval_front([base.front], base.back, stage)["mse"][0])) for stage in stages}
    final_top = TopK(top_k, final_sort)
    stage_tops = {stage: TopK(top_k, final_sort) for stage in stages}
    batch: list[tuple[list[int], dict[str, Any]]] = []
    processed = 0

    def consume() -> None:
        nonlocal batch, processed
        if not batch:
            return
        front_orders = [item[0] for item in batch]
        active = list(range(len(batch)))
        seen_stage: dict[int, dict[int, float]] = {idx: {} for idx in active}
        for stage in stages:
            if not active:
                break
            metrics = ctx.eval_front([front_orders[idx] for idx in active], base.back, stage)
            cutoff = base_mses[stage] * (1.0 - pass_margin)
            next_active: list[int] = []
            for local_idx, idx in enumerate(active):
                mse = finite(float(metrics["mse"][local_idx]))
                seen_stage[idx][stage] = mse
                row = {**batch[idx][1], "mse": mse, "stage": stage_name(stage), "front_order": order_text(front_orders[idx]), "back_order": order_text(base.back)}
                stage_tops[stage].add(row)
                if mse < cutoff:
                    next_active.append(idx)
            active = next_active
        final_stage = stages[-1]
        for idx in active:
            if final_stage in seen_stage[idx]:
                final_top.add({**batch[idx][1], "mse": seen_stage[idx][final_stage], "front_order": order_text(front_orders[idx]), "back_order": order_text(base.back)})
        processed += len(batch)
        batch = []

    for item in candidates:
        batch.append(item)
        if len(batch) >= batch_size:
            consume()
    consume()
    return final_top.rows(), {stage: top.rows() for stage, top in stage_tops.items()}, base_mses, processed


def search_two_front_swaps(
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
    stages: str | list[int] = "32,256,2048,0",
    sample_seed: int = 20260508,
    top_k: int = 20000,
    pass_margin: float = 0.0,
) -> Path:
    started = time.time()
    output_dir.mkdir(parents=True, exist_ok=True)
    stage_values = parse_stages(stages)
    base = load_base(base_csv, base_rank)
    ctx = make_context(pieces_dir=pieces_dir, csv_path=csv_path, target_column=target_column, device_name=device_name, row_batch_size=row_batch_size, sample_seed=sample_seed, stages=stage_values)

    def candidates() -> Iterator[tuple[list[int], dict[str, Any]]]:
        for perm, path, kind in iter_unique_two_swap_perms(48):
            yield apply_perm(base.front, perm), {"swap_path": " ".join(swap_text(item) for item in path), "swap_kind": kind}

    final_rows, stage_rows, base_mses, processed = run_front_cascade(ctx=ctx, base=base, candidates=candidates(), stages=stage_values, top_k=top_k, pass_margin=pass_margin, batch_size=candidate_batch_size, final_sort=("swap_path",))
    result = output_dir / "top_all_two_front_swap_cascade_full_pass_mse.csv"
    write_csv(result, final_rows)
    for stage, rows in stage_rows.items():
        write_csv(output_dir / f"top_all_two_front_swap_{stage_name(stage)}_mse.csv", rows)
    write_base_and_summary(output_dir, base, {"elapsed_seconds": time.time() - started, "processed": processed, "base_mses": base_mses, "best": final_rows[:20]})
    return result


def run_full_cascade(
    *,
    ctx: SearchContext,
    base_mses: dict[int, float],
    candidates: Iterator[tuple[list[int], list[int], dict[str, Any]]],
    stages: tuple[int, ...],
    top_k: int,
    pass_margin: float,
    batch_size: int,
    sort_keys: tuple[str, ...],
    important_threshold: float,
) -> tuple[list[dict[str, Any]], dict[int, list[dict[str, Any]]], list[dict[str, Any]], int]:
    stage_tops = {stage: TopK(top_k, sort_keys) for stage in stages}
    final_top = TopK(top_k, sort_keys)
    important: list[dict[str, Any]] = []
    batch: list[tuple[list[int], list[int], dict[str, Any]]] = []
    processed = 0

    def consume() -> None:
        nonlocal batch, processed
        if not batch:
            return
        fronts = [item[0] for item in batch]
        backs = [item[1] for item in batch]
        active = list(range(len(batch)))
        seen: dict[int, dict[str, float]] = {idx: {} for idx in active}
        for stage in stages:
            if not active:
                break
            metrics = ctx.eval_full([fronts[idx] for idx in active], [backs[idx] for idx in active], stage)
            cutoff = base_mses[stage] * (1.0 - pass_margin)
            next_active: list[int] = []
            for local_idx, idx in enumerate(active):
                mse = finite(float(metrics["mse"][local_idx]))
                seen[idx][f"{stage_name(stage)}_mse"] = mse
                stage_tops[stage].add({**batch[idx][2], "mse": mse, "front_order": order_text(fronts[idx]), "back_order": order_text(backs[idx])})
                if mse < cutoff:
                    next_active.append(idx)
            active = next_active
        final_key = f"{stage_name(stages[-1])}_mse"
        for idx, stage_metrics in seen.items():
            if final_key not in stage_metrics:
                continue
            mse = stage_metrics[final_key]
            row = {**batch[idx][2], **stage_metrics, "mse": mse, "improvement_ratio": finite((base_mses[stages[-1]] - mse) / base_mses[stages[-1]]) if base_mses[stages[-1]] > 0 else 0.0, "front_order": order_text(fronts[idx]), "back_order": order_text(backs[idx])}
            final_top.add(row)
            if float(row["improvement_ratio"]) > important_threshold:
                important.append(row)
        processed += len(batch)
        batch = []

    for item in candidates:
        batch.append(item)
        if len(batch) >= batch_size:
            consume()
    consume()
    return final_top.rows(), {stage: top.rows() for stage, top in stage_tops.items()}, important, processed


def search_swap_then_move(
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
    stages: str | list[int] = "32,256,2048,0",
    sample_seed: int = 20260508,
    top_k: int = 5000,
    pass_margin: float = 0.0,
    include_no_front_swap: bool = True,
    include_no_block_move: bool = True,
    include_end_gaps: bool = False,
    important_threshold: float = 0.005,
) -> Path:
    started = time.time()
    output_dir.mkdir(parents=True, exist_ok=True)
    stage_values = parse_stages(stages)
    base = load_base(base_csv, base_rank)
    ctx = make_context(pieces_dir=pieces_dir, csv_path=csv_path, target_column=target_column, device_name=device_name, row_batch_size=row_batch_size, sample_seed=sample_seed, stages=stage_values)
    base_mses = {stage: finite(float(ctx.eval_full([base.front], [base.back], stage)["mse"][0])) for stage in stage_values}
    swaps = iter_front_swaps(48, include_identity=include_no_front_swap)
    moves = iter_moves(48, internal_gaps_only=not include_end_gaps, include_identity=include_no_block_move)

    def candidates() -> Iterator[tuple[list[int], list[int], dict[str, Any]]]:
        for front_swap in swaps:
            swapped_front = apply_swap(base.front, front_swap)
            for block_move in moves:
                yield apply_move(swapped_front, block_move), apply_move(base.back, block_move), {"front_swap": swap_text(front_swap), "block_move": move_text(block_move)}

    final_rows, stage_rows, important_rows, processed = run_full_cascade(ctx=ctx, base_mses=base_mses, candidates=candidates(), stages=stage_values, top_k=top_k, pass_margin=pass_margin, batch_size=candidate_batch_size, sort_keys=("front_swap", "block_move"), important_threshold=important_threshold)
    for stage, rows in stage_rows.items():
        write_csv(output_dir / f"top_front_swap_then_block_move_{stage_name(stage)}_mse.csv", rows)
    write_csv(output_dir / "top_front_swap_then_block_move_full_mse.csv", final_rows)
    important_rows.sort(key=lambda row: (float(row["mse"]), str(row["front_swap"]), str(row["block_move"])))
    write_csv(output_dir / "important_gt_0p5pct.csv", important_rows)
    result = output_dir / "best_sequence.csv"
    if final_rows:
        write_csv(result, [final_rows[0]])
    write_base_and_summary(output_dir, base, {"elapsed_seconds": time.time() - started, "processed": processed, "base_mses": base_mses, "best": final_rows[:20]})
    return result
