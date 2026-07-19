from __future__ import annotations

from typing import Any

import numpy as np
import torch

from train_front.model import SoftPermutationFrontNet
from data_io import finite


def hungarian_assignment(cost: np.ndarray) -> list[tuple[int, int]]:
    matrix = np.asarray(cost, dtype=np.float64)
    n, m = matrix.shape
    u = [0.0] * (n + 1)
    v = [0.0] * (m + 1)
    p = [0] * (m + 1)
    way = [0] * (m + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [float("inf")] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = float("inf")
            j1 = 0
            for j in range(1, m + 1):
                if used[j]:
                    continue
                cur = float(matrix[i0 - 1, j - 1]) - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    return sorted((p[j] - 1, j - 1) for j in range(1, m + 1) if p[j] != 0)


def assignment_from_probs(prob: np.ndarray, front_ids: list[int]) -> list[int]:
    cost = -np.asarray(prob, dtype=np.float64)
    try:
        from scipy.optimize import linear_sum_assignment

        rows, cols = linear_sum_assignment(cost)
        pairs = sorted(zip(rows.tolist(), cols.tolist(), strict=True), key=lambda item: item[0])
    except Exception:
        pairs = hungarian_assignment(cost)
    return [int(front_ids[col]) for _row, col in pairs]


def probability_rows(
    *,
    model: SoftPermutationFrontNet,
    probs: torch.Tensor,
    top_k: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    prob_np = probs.detach().cpu().numpy()
    logit_np = model.logits.detach().cpu().numpy()
    assignments = assignment_from_probs(prob_np, model.front_ids)
    assigned_by_slot = {slot: piece for slot, piece in enumerate(assignments, start=1)}
    all_rows: list[dict[str, Any]] = []
    top_rows: list[dict[str, Any]] = []
    for slot in range(48):
        for rank, col in enumerate(np.argsort(-prob_np[slot]), start=1):
            row = {
                "slot": slot + 1,
                "back_piece": int(model.back_ids[slot]),
                "front_piece": int(model.front_ids[col]),
                "prob": finite(float(prob_np[slot, col])),
                "logit": finite(float(logit_np[slot, col])),
                "rank": rank,
                "is_assigned": int(assigned_by_slot[slot + 1] == int(model.front_ids[col])),
            }
            all_rows.append(row)
            if rank <= top_k:
                top_rows.append(row)

    assignment_rows: list[dict[str, Any]] = []
    for slot, front_piece in enumerate(assignments, start=1):
        col = model.front_ids.index(front_piece)
        rank = 1 + int(np.sum(prob_np[slot - 1] > prob_np[slot - 1, col]))
        assignment_rows.append(
            {
                "slot": slot,
                "back_piece": int(model.back_ids[slot - 1]),
                "assigned_front_piece": int(front_piece),
                "assignment_prob": finite(float(prob_np[slot - 1, col])),
                "slot_rank_by_prob": rank,
            }
        )
    return all_rows, top_rows, assignment_rows
