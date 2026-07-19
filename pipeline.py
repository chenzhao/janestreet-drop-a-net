#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recover_back.back import recover_back_order
from pipeline_helpers import (
    derive_front_positions,
    evaluate_sequence,
    read_best,
    row_orders,
    run_policy_training,
    write_single_sequence,
)
from refine_order.cascade import search_swap_then_move, search_two_front_swaps
from refine_order.iterative import search_iterative_blocks
from refine_order.simple import search_block_swap, search_one_front_swap, search_position_perm, search_window_perm


def main() -> None:
    parser = argparse.ArgumentParser(description="Order recovery pipeline from pieces and CSV.")
    parser.add_argument("--pieces-dir", type=Path, default=Path("pieces"))
    parser.add_argument("--csv-path", type=Path, default=Path("historical_data.csv"))
    parser.add_argument("--target-column", choices=("pred", "true"), default="pred")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/recovery"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--epochs", type=int, default=900)
    parser.add_argument("--policy-batch-size", type=int, default=256)
    parser.add_argument("--policy-eval-samples", type=int, default=512)
    parser.add_argument("--candidate-batch-size", type=int, default=4096)
    parser.add_argument("--row-batch-size", type=int, default=2048)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    back_json = args.output_dir / "back_order.json"
    if not args.resume or not back_json.exists():
        back_order = recover_back_order(args.pieces_dir)
        back_json.write_text(json.dumps({"front_to_back_piece_ids": back_order}, indent=2) + "\n", encoding="utf-8")
        print("[back] " + " ".join(map(str, back_order)), flush=True)
    else:
        back_order = json.loads(back_json.read_text(encoding="utf-8"))["front_to_back_piece_ids"]

    front_dir = args.output_dir / "train_front"
    front_summary = front_dir / "summary.json"
    if not args.resume or not front_summary.exists():
        run_policy_training(
            back_json=back_json,
            front_dir=front_dir,
            pieces_dir=args.pieces_dir,
            csv_path=args.csv_path,
            target_column=args.target_column,
            device=args.device,
            epochs=args.epochs,
            policy_batch_size=args.policy_batch_size,
            row_batch_size=args.row_batch_size,
            policy_eval_samples=args.policy_eval_samples,
        )
    summary = json.loads(front_summary.read_text(encoding="utf-8"))
    front, back = [int(item) for item in summary["assigned_front_order"]], [int(item) for item in summary["back_order"]]
    metrics = evaluate_sequence(
        pieces_dir=args.pieces_dir,
        csv_path=args.csv_path,
        target_column=args.target_column,
        device_name=args.device,
        row_batch_size=args.row_batch_size,
        front=front,
        back=back,
    )
    current_csv = args.output_dir / "base_front_training_sequence.csv"
    write_single_sequence(current_csv, name="front_training_base", metrics=metrics, front=front, back=back)
    print(f"[base] mse={metrics['mse']:.12g}", flush=True)

    steps: list[dict[str, object]] = []

    def adopt(csv_path: Path, name: str) -> None:
        nonlocal current_csv, front, back, metrics
        row = read_best(csv_path)
        cand_front, cand_back = row_orders(row)
        cand_metrics = evaluate_sequence(
            pieces_dir=args.pieces_dir,
            csv_path=args.csv_path,
            target_column=args.target_column,
            device_name=args.device,
            row_batch_size=args.row_batch_size,
            front=cand_front,
            back=cand_back,
        )
        improved = cand_metrics["mse"] < metrics["mse"]
        steps.append({"step": name, "candidate_mse": cand_metrics["mse"], "previous_mse": metrics["mse"], "accepted": improved})
        print(f"[step] {name} candidate={cand_metrics['mse']:.12g} previous={metrics['mse']:.12g} accepted={improved}", flush=True)
        if improved:
            front, back, metrics = cand_front, cand_back, cand_metrics
            current_csv = args.output_dir / f"{len(steps):02d}_{name}_sequence.csv"
            write_single_sequence(current_csv, name=name, metrics=metrics, front=front, back=back)

    two_dir = args.output_dir / "01_two_front_swaps"
    if not args.resume or not (two_dir / "top_all_two_front_swap_cascade_full_pass_mse.csv").exists():
        search_two_front_swaps(
            base_csv=current_csv,
            pieces_dir=args.pieces_dir,
            csv_path=args.csv_path,
            target_column=args.target_column,
            output_dir=two_dir,
            device_name=args.device,
            candidate_batch_size=args.candidate_batch_size,
            row_batch_size=args.row_batch_size,
            stages="32,256,2048,0",
        )
    adopt(two_dir / "top_all_two_front_swap_cascade_full_pass_mse.csv", "two_front_swaps")

    one_scan_dir = args.output_dir / "02_one_front_scan"
    search_one_front_swap(
        base_csv=current_csv,
        pieces_dir=args.pieces_dir,
        csv_path=args.csv_path,
        target_column=args.target_column,
        output_dir=one_scan_dir,
        device_name=args.device,
        candidate_batch_size=args.candidate_batch_size,
        row_batch_size=args.row_batch_size,
    )
    positions = derive_front_positions(one_scan_dir / "top_one_front_swap_mse.csv")
    pos_dir = args.output_dir / "03_derived_front_positions"
    search_position_perm(
        base_csv=current_csv,
        pieces_dir=args.pieces_dir,
        csv_path=args.csv_path,
        target_column=args.target_column,
        output_dir=pos_dir,
        device_name=args.device,
        candidate_batch_size=args.candidate_batch_size,
        row_batch_size=args.row_batch_size,
        positions=positions,
        mode="front",
    )
    adopt(pos_dir / "suspicious_position_perm_mse.csv", "derived_front_position_perm")

    window_dir = args.output_dir / "04_window_block_perm_len6"
    search_window_perm(
        base_csv=current_csv,
        pieces_dir=args.pieces_dir,
        csv_path=args.csv_path,
        target_column=args.target_column,
        output_dir=window_dir,
        device_name=args.device,
        candidate_batch_size=args.candidate_batch_size,
        row_batch_size=args.row_batch_size,
        window_length=6,
    )
    adopt(window_dir / "top_window_block_perm_mse.csv", "window_block_perm_len6")

    for round_idx in range(1, 7):
        before = metrics["mse"]
        one_dir = args.output_dir / f"05_round{round_idx}_one_front_swap"
        search_one_front_swap(
            base_csv=current_csv,
            pieces_dir=args.pieces_dir,
            csv_path=args.csv_path,
            target_column=args.target_column,
            output_dir=one_dir,
            device_name=args.device,
            candidate_batch_size=args.candidate_batch_size,
            row_batch_size=args.row_batch_size,
        )
        adopt(one_dir / "top_one_front_swap_mse.csv", f"round{round_idx}_one_front_swap")
        block_dir = args.output_dir / f"06_round{round_idx}_block_swap"
        search_block_swap(
            base_csv=current_csv,
            pieces_dir=args.pieces_dir,
            csv_path=args.csv_path,
            target_column=args.target_column,
            output_dir=block_dir,
            device_name=args.device,
            candidate_batch_size=args.candidate_batch_size,
            row_batch_size=args.row_batch_size,
            max_distance=47,
        )
        adopt(block_dir / "top_block_swap_mse.csv", f"round{round_idx}_block_swap")
        if metrics["mse"] >= before:
            break

    for round_idx in range(1, 8):
        before = metrics["mse"]
        combo_dir = args.output_dir / f"07_round{round_idx}_front_swap_then_block_move"
        search_swap_then_move(
            base_csv=current_csv,
            pieces_dir=args.pieces_dir,
            csv_path=args.csv_path,
            target_column=args.target_column,
            output_dir=combo_dir,
            device_name=args.device,
            candidate_batch_size=args.candidate_batch_size,
            row_batch_size=args.row_batch_size,
            stages="32,256,2048,0",
            include_no_front_swap=True,
            include_no_block_move=True,
        )
        adopt(combo_dir / "best_sequence.csv", f"round{round_idx}_front_swap_then_block_move")
        if metrics["mse"] >= before:
            break

    block_move_dir = args.output_dir / "08_iterative_block_move_swap"
    search_iterative_blocks(
        base_csv=current_csv,
        pieces_dir=args.pieces_dir,
        csv_path=args.csv_path,
        target_column=args.target_column,
        output_dir=block_move_dir,
        device_name=args.device,
        candidate_batch_size=args.candidate_batch_size,
        row_batch_size=args.row_batch_size,
        max_iters=80,
    )
    adopt(block_move_dir / "best_sequence.csv", "iterative_block_move_swap")

    final_payload = {
        "target_column": args.target_column,
        "mse": metrics["mse"],
        "front_order": front,
        "back_order": back,
        "steps": steps,
    }
    (args.output_dir / "final_order.json").write_text(json.dumps(final_payload, indent=2) + "\n", encoding="utf-8")
    write_single_sequence(args.output_dir / "final_sequence.csv", name="final", metrics=metrics, front=front, back=back)
    print(json.dumps(final_payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
