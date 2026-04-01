"""Probe-conditioned ITI hook utilities.

This module provides a reusable forward hook that modifies the last-token
residual stream at a target layer when probe confidence exceeds a threshold.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch


@dataclass
class ProbeArtifacts:
    coef: np.ndarray
    intercept: np.ndarray
    classes: np.ndarray


@dataclass
class ITIStats:
    num_seen: int = 0
    num_triggered: int = 0


class ProbeConditionedITIHook:
    """Forward hook applying h* += alpha * v when confidence > delta."""

    def __init__(
        self,
        probe: ProbeArtifacts,
        v_probe: np.ndarray,
        alpha: float,
        delta: float,
        device: torch.device,
        target_class: Optional[int] = None,
    ) -> None:
        self.alpha = float(alpha)
        self.delta = float(delta)
        self.target_class = target_class
        self.stats = ITIStats()

        coef = np.asarray(probe.coef, dtype=np.float32)
        intercept = np.asarray(probe.intercept, dtype=np.float32)
        classes = np.asarray(probe.classes, dtype=np.int32)

        if coef.ndim != 2:
            raise ValueError("Probe coef must be rank-2 [num_classes, hidden_size]")

        self.coef_t = torch.tensor(coef, dtype=torch.float32, device=device)
        self.intercept_t = torch.tensor(intercept, dtype=torch.float32, device=device)
        self.classes_t = torch.tensor(classes, dtype=torch.int32, device=device)

        direction = np.asarray(v_probe, dtype=np.float32)
        if direction.ndim != 1:
            raise ValueError("v_probe must be rank-1 [hidden_size]")
        if np.isnan(direction).any():
            raise ValueError("v_probe contains NaN")

        direction_t = torch.tensor(direction, dtype=torch.float32, device=device)
        norm = torch.linalg.norm(direction_t)
        if torch.isclose(norm, torch.tensor(0.0, device=device)):
            raise ValueError("Probe intervention direction has zero norm")
        self.direction_t = direction_t / norm

    def _confidence(self, h_last: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = h_last.float() @ self.coef_t.T + self.intercept_t
        probs = torch.softmax(logits, dim=-1)

        if self.target_class is None:
            confidence, pred_idx = torch.max(probs, dim=-1)
            return confidence, pred_idx

        target_idx = torch.where(self.classes_t == int(self.target_class))[0][0]
        confidence = probs[:, target_idx]
        pred_idx = torch.full_like(confidence, int(target_idx.item()), dtype=torch.long)
        return confidence, pred_idx

    def __call__(self, module, inputs, output):
        # HF decoder layer outputs are typically tuples: (hidden_states, ...)
        if isinstance(output, tuple):
            hidden = output[0]
            tail = output[1:]
        else:
            hidden = output
            tail = None

        if hidden.ndim != 3:
            return output

        self.stats.num_seen += int(hidden.shape[0])

        h_last = hidden[:, -1, :]
        confidence, _ = self._confidence(h_last)
        trigger_mask = confidence > self.delta

        if torch.any(trigger_mask):
            self.stats.num_triggered += int(torch.sum(trigger_mask).item())
            h_mod = h_last.clone()
            direction = self.direction_t.to(device=h_mod.device, dtype=h_mod.dtype)
            h_mod[trigger_mask] = h_mod[trigger_mask] + self.alpha * direction
            hidden = hidden.clone()
            hidden[:, -1, :] = h_mod.to(hidden.dtype)

        if tail is None:
            return hidden
        return (hidden, *tail)
