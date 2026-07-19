from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from train_front.data import PieceBank


EPS = 1e-12


class SoftPermutationFrontNet(nn.Module):
    def __init__(self, bank: PieceBank, *, init_noise: float, seed: int) -> None:
        super().__init__()
        self.register_buffer("front_weight", bank.front_weight)
        self.register_buffer("front_bias", bank.front_bias)
        self.register_buffer("back_weight", bank.back_weight)
        self.register_buffer("back_bias", bank.back_bias)
        self.register_buffer("output_weight", bank.output_weight)
        self.register_buffer("output_bias", bank.output_bias)
        self.front_ids = list(bank.front_ids)
        self.back_ids = list(bank.back_ids)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        logits = torch.empty(48, 48).normal_(mean=0.0, std=init_noise, generator=generator)
        self.logits = nn.Parameter(logits.to(device=bank.front_weight.device))

    def row_policy_probs(self, temperature: float) -> torch.Tensor:
        return torch.softmax(self.logits / max(float(temperature), EPS), dim=1)

    def matrix_stats(self, probs: torch.Tensor) -> dict[str, float]:
        clamped = probs.clamp_min(EPS)
        entropy = -(clamped * clamped.log()).sum(dim=1)
        return {
            "avg_row_entropy": float(entropy.mean().detach().cpu().item()),
            "avg_row_max_prob": float(probs.max(dim=1).values.mean().detach().cpu().item()),
            "min_row_sum": float(probs.sum(dim=1).min().detach().cpu().item()),
            "max_row_sum": float(probs.sum(dim=1).max().detach().cpu().item()),
            "min_col_sum": float(probs.sum(dim=0).min().detach().cpu().item()),
            "max_col_sum": float(probs.sum(dim=0).max().detach().cpu().item()),
        }

    def forward_hard_indices(self, x: torch.Tensor, front_indices: torch.Tensor) -> torch.Tensor:
        for layer, front_index in enumerate(front_indices.tolist()):
            hidden = torch.relu(F.linear(x, self.front_weight[front_index], self.front_bias[front_index]))
            x = x + F.linear(hidden, self.back_weight[layer], self.back_bias[layer])
        return F.linear(x, self.output_weight, self.output_bias).reshape(-1)

    def sample_permutation(self, temperature: float) -> tuple[torch.Tensor, torch.Tensor]:
        chosen: list[torch.Tensor] = []
        log_terms: list[torch.Tensor] = []
        available = torch.ones(48, device=self.logits.device, dtype=torch.bool)
        scaled = self.logits / max(float(temperature), EPS)
        for slot in range(48):
            masked = scaled[slot].masked_fill(~available, -torch.inf)
            log_prob = torch.log_softmax(masked, dim=0)
            pick = torch.multinomial(log_prob.exp(), num_samples=1).squeeze(0)
            chosen.append(pick)
            log_terms.append(log_prob[pick])
            available[pick] = False
        return torch.stack(chosen), torch.stack(log_terms).sum()
