from __future__ import annotations

import csv
import heapq
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

import torch

from data_io import choose_device, finite, json_default, load_dataset, load_piece_bank, parse_number_list, write_csv
from refine_order.evaluate import evaluate_front_orders, evaluate_orders, make_back_tables, make_fixed_back_tables, make_front_tables


RANK_FIELDS = ("rank_global", "rank_by_mse", "rank_by_mse_topk", "rank_in_depth", "candidate_rank", "candidate_name", "rank")


@dataclass
class BaseOrder:
    csv_path: Path
    rank: str
    front: list[int]
    back: list[int]
    row: dict[str, str]

    def to_json(self) -> dict[str, Any]:
        return {
            "source_csv": str(self.csv_path),
            "source_rank": self.rank,
            "base_row": self.row,
            "front_order": self.front,
            "back_order": self.back,
        }


@dataclass
class TopK:
    limit: int
    sort_keys: tuple[str, ...] = ()
    heap: list[tuple[float, int, dict[str, Any]]] = field(default_factory=list)
    counter: int = 0

    def add(self, row: dict[str, Any]) -> None:
        self.counter += 1
        item = (-float(row["mse"]), self.counter, row)
        if len(self.heap) < self.limit:
            heapq.heappush(self.heap, item)
        elif item > self.heap[0]:
            heapq.heapreplace(self.heap, item)

    def rows(self) -> list[dict[str, Any]]:
        rows = [item[2] for item in sorted(self.heap, reverse=True)]
        rows.sort(key=lambda row: (float(row["mse"]), *[str(row.get(key, "")) for key in self.sort_keys]))
        for rank, row in enumerate(rows, start=1):
            row["rank_by_mse_topk"] = rank
        return rows


@dataclass
class SearchContext:
    pieces_dir: Path
    csv_path: Path
    target_column: str
    device_name: str
    row_batch_size: int
    sample_seed: int = 20260508
    sample_rows: int = 0
    stages: tuple[int, ...] = (0,)

    def __post_init__(self) -> None:
        self.device = choose_device(self.device_name)
        setup_device(self.device)
        self.datasets = {stage: load_dataset(self.csv_path, self.target_column, self.sample_rows if stage <= 0 else stage, self.sample_seed) for stage in self.stages}
        self.bank = load_piece_bank(self.pieces_dir, self.device)
        self.front_w, self.front_b = make_front_tables(self.bank, self.device)
        self.back_w, self.back_b = make_back_tables(self.bank, self.device)
        self.fixed_back_cache: dict[tuple[int, ...], tuple[list[torch.Tensor], list[torch.Tensor]]] = {}

    def eval_full(self, front_orders: list[list[int]], back_orders: list[list[int]], stage: int = 0) -> dict[str, Any]:
        features, target = self.datasets[stage]
        return evaluate_orders(
            front_batch=torch.tensor(front_orders, device=self.device, dtype=torch.long),
            back_batch=torch.tensor(back_orders, device=self.device, dtype=torch.long),
            front_w_table=self.front_w,
            front_b_table=self.front_b,
            back_w_table=self.back_w,
            back_b_table=self.back_b,
            output_weight=self.bank.output_weight,
            output_bias=self.bank.output_bias,
            features=features,
            target=target,
            device=self.device,
            row_batch_size=self.row_batch_size,
        )

    def eval_front(self, front_orders: list[list[int]], back_order: list[int], stage: int = 0) -> dict[str, Any]:
        features, target = self.datasets[stage]
        key = tuple(back_order)
        if key not in self.fixed_back_cache:
            self.fixed_back_cache[key] = make_fixed_back_tables(self.bank, back_order, self.device)
        back_weights, back_biases = self.fixed_back_cache[key]
        return evaluate_front_orders(
            order_batch=torch.tensor(front_orders, device=self.device, dtype=torch.long),
            front_w_table=self.front_w,
            front_b_table=self.front_b,
            back_weights=back_weights,
            back_biases=back_biases,
            output_weight=self.bank.output_weight,
            output_bias=self.bank.output_bias,
            features=features,
            target=target,
            device=self.device,
            row_batch_size=self.row_batch_size,
        )


def setup_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def load_base_orders(path: Path, rank: str = "1") -> tuple[list[int], list[int], dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if any(str(row.get(field, "")) == str(rank) for field in RANK_FIELDS):
                return parse_number_list(row["front_order"]), parse_number_list(row["back_order"]), row
    raise ValueError(f"rank/name {rank!r} not found in {path}")


def load_base(path: Path, rank: str = "1") -> BaseOrder:
    front, back, row = load_base_orders(path, rank)
    return BaseOrder(path, rank, front, back, row)


def write_base_and_summary(output_dir: Path, base: BaseOrder, summary: dict[str, Any]) -> None:
    (output_dir / "base_sequence.json").write_text(json.dumps(base.to_json(), indent=2, default=json_default) + "\n", encoding="utf-8")
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=json_default) + "\n", encoding="utf-8")


def order_text(order: Iterable[int]) -> str:
    return " ".join(str(item) for item in order)


def metric_row(metrics: dict[str, Any], idx: int) -> dict[str, float]:
    return {
        "mse": finite(float(metrics["mse"][idx])),
        "rmse": finite(float(metrics["rmse"][idx])),
        "mae": finite(float(metrics["mae"][idx])),
        "max_abs_error": finite(float(metrics["max_abs_error"][idx])),
        "pred_mean": finite(float(metrics["pred_mean"][idx])),
        "pred_std": finite(float(metrics["pred_std"][idx])),
    }


def parse_stages(stages: str | list[int] | tuple[int, ...]) -> tuple[int, ...]:
    values = [int(item) for item in stages.replace(",", " ").split() if item.strip()] if isinstance(stages, str) else [int(item) for item in stages]
    if not values or any(stage < 0 for stage in values):
        raise ValueError(f"stages must be non-empty and >= 0, got {values}")
    return tuple(values)


def stage_name(stage: int) -> str:
    return "full" if stage <= 0 else f"sample{stage}"


def batched(items: list[Any], size: int) -> Iterator[list[Any]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def make_context(
    *,
    pieces_dir: Path,
    csv_path: Path,
    target_column: str,
    device_name: str,
    row_batch_size: int,
    sample_seed: int = 20260508,
    sample_rows: int = 0,
    stages: tuple[int, ...] = (0,),
) -> SearchContext:
    return SearchContext(pieces_dir, csv_path, target_column, device_name, row_batch_size, sample_seed, sample_rows, stages)


def finish_simple_step(
    *,
    output_dir: Path,
    base: BaseOrder,
    rows: list[dict[str, Any]],
    full_name: str,
    top_name: str,
    top_k: int,
    started: float,
    sort_key: Callable[[dict[str, Any]], Any],
) -> Path:
    rows.sort(key=sort_key)
    for rank, row in enumerate(rows, start=1):
        row["rank_by_mse"] = rank
    write_csv(output_dir / full_name, rows)
    result = output_dir / top_name
    write_csv(result, rows[:top_k])
    write_base_and_summary(output_dir, base, {"elapsed_seconds": time.time() - started, "processed": len(rows), "base": base.to_json(), "best": rows[:20]})
    return result
