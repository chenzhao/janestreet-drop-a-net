from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from data_io import finite, json_default, parse_number_list, write_csv
from refine_order.ops import apply_move, apply_swap, iter_front_swaps, iter_moves, move_text, swap_text
from refine_order.state import batched, load_base, make_context, metric_row, order_text


def search_iterative_blocks(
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
    max_iters: int = 80,
    top_k: int = 50,
    important_threshold: float = 0.005,
    min_improvement: float = 0.0,
    include_end_gaps: bool = False,
) -> Path:
    started = time.time()
    output_dir.mkdir(parents=True, exist_ok=True)
    base = load_base(base_csv, base_rank)
    ctx = make_context(pieces_dir=pieces_dir, csv_path=csv_path, target_column=target_column, device_name=device_name, row_batch_size=row_batch_size)
    moves = iter_moves(48, internal_gaps_only=not include_end_gaps)
    swaps = iter_front_swaps(48)

    def eval_current(front: list[int], back: list[int]) -> float:
        return finite(float(ctx.eval_full([front], [back])["mse"][0]))

    def evaluate_ops(iteration: int, kind: str, base_mse: float, front: list[int], back: list[int]) -> list[dict[str, Any]]:
        ops = moves if kind == "move" else swaps
        rows: list[dict[str, Any]] = []
        for batch_ops in batched(ops, candidate_batch_size):
            if kind == "move":
                fronts = [apply_move(front, op) for op in batch_ops]
                backs = [apply_move(back, op) for op in batch_ops]
            else:
                fronts = [apply_swap(front, op) for op in batch_ops]
                backs = [apply_swap(back, op) for op in batch_ops]
            metrics = ctx.eval_full(fronts, backs)
            for idx, op in enumerate(batch_ops):
                mse = finite(float(metrics["mse"][idx]))
                rows.append({"iteration": iteration, "operation_type": kind, "operation": move_text(op) if kind == "move" else swap_text(op), **metric_row(metrics, idx), "improvement_ratio": finite((base_mse - mse) / base_mse) if base_mse > 0 else 0.0, "front_order": order_text(fronts[idx]), "back_order": order_text(backs[idx])})
        rows.sort(key=lambda row: (float(row["mse"]), str(row["operation_type"]), str(row["operation"])))
        return rows

    current_front, current_back, current_mse = base.front, base.back, eval_current(base.front, base.back)
    history: list[dict[str, Any]] = []
    all_important: list[dict[str, Any]] = []
    last_top_rows: list[dict[str, Any]] = []
    for iteration in range(1, max_iters + 1):
        move_rows = evaluate_ops(iteration, "move", current_mse, current_front, current_back)
        swap_rows = evaluate_ops(iteration, "swap", current_mse, current_front, current_back)
        top_rows = sorted(move_rows[:top_k] + swap_rows[:top_k], key=lambda row: (float(row["mse"]), str(row["operation_type"]), str(row["operation"])))
        for rank, row in enumerate(top_rows, start=1):
            row["rank_in_iteration"] = rank
        write_csv(output_dir / f"iteration_{iteration:02d}_top_move_or_swap.csv", top_rows)
        important = [row for row in move_rows + swap_rows if float(row["improvement_ratio"]) > important_threshold]
        all_important.extend(important)
        write_csv(output_dir / f"iteration_{iteration:02d}_important_gt_0p5pct.csv", important)
        best = top_rows[0]
        history.append({"iteration": iteration, "start_mse": current_mse, "best_operation_type": best["operation_type"], "best_operation": best["operation"], "best_mse": best["mse"], "improvement_ratio": best["improvement_ratio"], "front_order": best["front_order"], "back_order": best["back_order"]})
        last_top_rows = top_rows
        print(f"[iterative-blocks] iteration={iteration} best={best['operation_type']} {best['operation']} mse={float(best['mse']):.12g}", flush=True)
        if float(best["improvement_ratio"]) <= min_improvement:
            break
        current_mse = float(best["mse"])
        current_front = parse_number_list(best["front_order"])
        current_back = parse_number_list(best["back_order"])

    write_csv(output_dir / "iteration_history.csv", history)
    all_important.sort(key=lambda row: (int(row["iteration"]), float(row["mse"]), str(row["operation_type"]), str(row["operation"])))
    write_csv(output_dir / "important_gt_0p5pct_all_iterations.csv", all_important)
    result = output_dir / "best_sequence.csv"
    write_csv(result, [{"candidate_name": "iterative_block_move_swap_best", "rank_by_mse": 1, "target_column": target_column, "mse": current_mse, "front_order": order_text(current_front), "back_order": order_text(current_back)}])
    summary = {"elapsed_seconds": time.time() - started, "base_row": base.row, "iterations": len(history), "final_mse": current_mse, "final_front_order": current_front, "final_back_order": current_back, "history": history, "last_iteration_top": last_top_rows[:20]}
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=json_default) + "\n", encoding="utf-8")
    return result
