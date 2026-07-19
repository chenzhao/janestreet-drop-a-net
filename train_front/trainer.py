from __future__ import annotations

import argparse
import math
import time
from typing import Any

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from train_front.assignment import assignment_from_probs
from train_front.model import EPS, SoftPermutationFrontNet


def temperature_at_epoch(args: argparse.Namespace, epoch: int) -> float:
    return max(float(args.min_temperature), float(args.temperature) * (float(args.temperature_decay) ** max(0, epoch - 1)))


def batch_loader(dataset: TensorDataset, batch_size: int, seed: int, shuffle: bool) -> DataLoader:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator)


@torch.no_grad()
def eval_hard_order_loss(
    model: SoftPermutationFrontNet,
    dataset: TensorDataset | None,
    front_order: list[int],
    batch_size: int,
) -> float:
    if dataset is None:
        return math.nan
    front_index_by_id = {piece: idx for idx, piece in enumerate(model.front_ids)}
    front_indices = torch.tensor([front_index_by_id[piece] for piece in front_order], device=model.logits.device)
    loader = batch_loader(dataset, batch_size, seed=17, shuffle=False)
    total = 0.0
    count = 0
    model.eval()
    for xb, yb in loader:
        pred = model.forward_hard_indices(xb, front_indices)
        total += float(F.mse_loss(pred, yb, reduction="sum").detach().cpu().item())
        count += int(yb.numel())
    return total / max(1, count)


def row_entropy(probs: torch.Tensor) -> torch.Tensor:
    return -(probs.clamp_min(EPS) * probs.clamp_min(EPS).log()).sum(dim=1).mean()


@torch.no_grad()
def estimate_policy_marginals(model: SoftPermutationFrontNet, samples: int, temperature: float) -> torch.Tensor:
    counts = torch.zeros(48, 48, device=model.logits.device, dtype=torch.float32)
    for _ in range(max(1, int(samples))):
        indices, _log_prob = model.sample_permutation(temperature)
        counts[torch.arange(48, device=model.logits.device), indices] += 1.0
    return counts / float(max(1, int(samples)))


def train_policy(
    model: SoftPermutationFrontNet,
    train_set: TensorDataset,
    val_set: TensorDataset | None,
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    optimizer = torch.optim.AdamW([model.logits], lr=args.lr, betas=(args.beta1, args.beta2), weight_decay=args.weight_decay)
    loader = batch_loader(train_set, args.batch_size, args.seed + 23, shuffle=True)
    baseline: float | None = None
    best_metric = math.inf
    best_epoch = 0
    best_state: torch.Tensor | None = None
    bad_epochs = 0
    log_rows: list[dict[str, Any]] = []
    started = time.time()
    epochs_run = 0

    for epoch in range(1, args.epochs + 1):
        epochs_run = epoch
        model.train()
        temperature = temperature_at_epoch(args, epoch)
        train_sum = 0.0
        train_count = 0
        grad_norm = 0.0

        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            terms: list[torch.Tensor] = []
            batch_loss_sum = 0.0
            for _ in range(args.policy_samples_per_batch):
                front_indices, log_prob = model.sample_permutation(temperature)
                pred = model.forward_hard_indices(xb, front_indices)
                mse = F.mse_loss(pred, yb)
                loss_value = float(mse.detach().cpu().item())
                baseline = loss_value if baseline is None else args.policy_baseline_beta * baseline + (1.0 - args.policy_baseline_beta) * loss_value
                terms.append(torch.as_tensor(loss_value - baseline, device=model.logits.device) * log_prob)
                batch_loss_sum += loss_value
            loss = torch.stack(terms).mean() - args.policy_entropy_bonus * row_entropy(model.row_policy_probs(temperature))
            loss.backward()
            if args.grad_clip > 0:
                grad_norm = float(torch.nn.utils.clip_grad_norm_([model.logits], args.grad_clip).detach().cpu().item())
            optimizer.step()
            train_sum += batch_loss_sum / max(1, args.policy_samples_per_batch) * int(yb.numel())
            train_count += int(yb.numel())

        train_loss = train_sum / max(1, train_count)
        probs = estimate_policy_marginals(model, args.policy_eval_samples, temperature)
        front_order = assignment_from_probs(probs.detach().cpu().numpy(), model.front_ids)
        metric_set = val_set if val_set is not None else train_set
        hard_metric = eval_hard_order_loss(model, metric_set, front_order, args.eval_batch_size)
        improved = hard_metric < best_metric - args.min_delta
        if improved:
            best_metric = hard_metric
            best_epoch = epoch
            best_state = model.logits.detach().cpu().clone()
            bad_epochs = 0
        else:
            bad_epochs += 1

        stats = model.matrix_stats(probs)
        if epoch == 1 or epoch % args.log_every == 0 or improved or epoch == args.epochs:
            row = {
                "epoch": epoch,
                "temperature": temperature,
                "train_sample_loss": train_loss,
                "hard_val_loss": hard_metric,
                "best_metric": best_metric,
                "best_epoch": best_epoch,
                "baseline": baseline if baseline is not None else 0.0,
                "grad_norm": grad_norm,
                "elapsed_seconds": time.time() - started,
                **stats,
            }
            log_rows.append(row)
            print(
                "[policy] "
                f"epoch={epoch} temp={temperature:.4g} sample={train_loss:.9g} "
                f"hard={hard_metric:.9g} best={best_metric:.9g}@{best_epoch} "
                f"maxp={stats['avg_row_max_prob']:.4g}",
                flush=True,
            )

        if args.patience > 0 and bad_epochs >= args.patience:
            print(f"[early-stop] epoch={epoch} best_epoch={best_epoch} best_metric={best_metric:.9g}", flush=True)
            break

    if best_state is not None and args.restore_best:
        with torch.no_grad():
            model.logits.copy_(best_state.to(model.logits.device))

    final_temperature = temperature_at_epoch(args, epochs_run)
    final_probs = estimate_policy_marginals(model, args.policy_eval_samples, final_temperature)
    final_order = assignment_from_probs(final_probs.detach().cpu().numpy(), model.front_ids)
    final_train_loss = eval_hard_order_loss(model, train_set, final_order, args.eval_batch_size)
    final_val_loss = eval_hard_order_loss(model, val_set, final_order, args.eval_batch_size) if val_set is not None else final_train_loss
    return log_rows, {
        "epochs_run": int(epochs_run),
        "best_epoch": int(best_epoch),
        "best_metric": float(best_metric),
        "final_temperature": float(final_temperature),
        "final_train_loss": float(final_train_loss),
        "final_val_loss": float(final_val_loss),
        "restored_best": bool(args.restore_best),
    }
