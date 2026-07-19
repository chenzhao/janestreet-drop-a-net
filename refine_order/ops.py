from __future__ import annotations

from typing import Iterator


def iter_front_swaps(n: int = 48, include_identity: bool = False) -> list[tuple[int, int]]:
    swaps = [(i, j) for i in range(n) for j in range(i + 1, n)]
    return [(-1, -1), *swaps] if include_identity else swaps


def iter_block_swaps(n: int, max_distance: int) -> list[tuple[int, int]]:
    return [(i, j) for i in range(n) for j in range(i + 1, min(n, i + max_distance + 1))]


def iter_moves(n: int, *, internal_gaps_only: bool, include_identity: bool = False) -> list[tuple[int, int]]:
    moves: list[tuple[int, int]] = [(-1, -1)] if include_identity else []
    for source in range(n):
        for target in range(n):
            if target != source and not (internal_gaps_only and target in (0, n - 1)):
                moves.append((source, target))
    return moves


def apply_swap(order: list[int], swap: tuple[int, int]) -> list[int]:
    i, j = swap
    if i < 0 and j < 0:
        return list(order)
    out = list(order)
    out[i], out[j] = out[j], out[i]
    return out


def apply_move(order: list[int], move: tuple[int, int]) -> list[int]:
    source, target = move
    if source < 0 and target < 0:
        return list(order)
    out = list(order)
    value = out.pop(source)
    out.insert(target, value)
    return out


def apply_block_swap(front: list[int], back: list[int], swap: tuple[int, int]) -> tuple[list[int], list[int]]:
    return apply_swap(front, swap), apply_swap(back, swap)


def apply_perm(order: list[int], perm: tuple[int, ...]) -> list[int]:
    return [order[idx] for idx in perm]


def swap_text(swap: tuple[int, int]) -> str:
    return "none" if swap[0] < 0 and swap[1] < 0 else f"{swap[0] + 1}-{swap[1] + 1}"


def move_text(move: tuple[int, int]) -> str:
    return "none" if move[0] < 0 and move[1] < 0 else f"{move[0] + 1}->{move[1] + 1}"


def iter_unique_two_swap_perms(n: int) -> Iterator[tuple[tuple[int, ...], tuple[tuple[int, int], tuple[int, int]], str]]:
    swaps = iter_front_swaps(n)
    identity = tuple(range(n))
    seen: set[tuple[int, ...]] = {identity}
    for first in swaps:
        after_first = apply_swap(list(identity), first)
        for second in swaps:
            perm = tuple(apply_swap(after_first, second))
            if perm in seen:
                continue
            seen.add(perm)
            kind = "disjoint" if len({first[0], first[1], second[0], second[1]}) == 4 else "overlap_3cycle"
            yield perm, (first, second), kind


def parse_positions(text: str | list[int]) -> list[int]:
    values = [int(item) for item in text] if isinstance(text, list) else [int(item) for item in text.replace(",", " ").split() if item.strip()]
    if len(set(values)) != len(values) or any(item < 1 or item > 48 for item in values):
        raise ValueError(f"positions must be unique values in 1..48, got {values}")
    return values


def build_position_jobs(mode: str, perms: list[tuple[int, ...]]) -> list[tuple[str, tuple[int, ...], tuple[int, ...]]]:
    if mode == "independent":
        return [(mode, front_perm, back_perm) for front_perm in perms for back_perm in perms]
    jobs: list[tuple[str, tuple[int, ...], tuple[int, ...]]] = []
    for item in (["block", "front", "back"] if mode == "quick" else [mode]):
        for perm in perms:
            if item == "block":
                jobs.append((item, perm, perm))
            elif item == "front":
                jobs.append((item, perm, tuple(range(len(perm)))))
            elif item == "back":
                jobs.append((item, tuple(range(len(perm))), perm))
            else:
                raise ValueError(f"unknown mode {item!r}")
    return jobs


def apply_position_perm(base_front: list[int], base_back: list[int], positions: list[int], front_perm: tuple[int, ...], back_perm: tuple[int, ...]) -> tuple[list[int], list[int]]:
    front = list(base_front)
    back = list(base_back)
    pos0 = [item - 1 for item in positions]
    src_front = [base_front[item] for item in pos0]
    src_back = [base_back[item] for item in pos0]
    for dest_idx, src_idx in enumerate(front_perm):
        front[pos0[dest_idx]] = src_front[src_idx]
    for dest_idx, src_idx in enumerate(back_perm):
        back[pos0[dest_idx]] = src_back[src_idx]
    return front, back


def apply_window_perm(order: list[int], start: int, perm: tuple[int, ...]) -> list[int]:
    out = list(order)
    window = out[start : start + len(perm)]
    out[start : start + len(perm)] = [window[item] for item in perm]
    return out
