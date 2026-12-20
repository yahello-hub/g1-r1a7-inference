"""Temporal ensembling of asynchronously produced action chunks."""

from typing import Any

import numpy as np


class ActionChunkBuffer:
    """Blend overlapping action chunks on one absolute control-step timeline.

    Each chunk predicts absolute control steps ``origin_step + k``. Instead of
    executing one chunk until it runs out and then jumping into the next one,
    every live chunk votes on the *current* step and the votes are averaged with
    weight ``exp(-coeff * k)``. Older chunks fade out gradually, so the target
    never steps discontinuously at a chunk boundary. This is the temporal
    ensembling from the ACT paper, applied across asynchronous inferences.
    """

    def __init__(self, horizon: int, coeff: float, max_live: int = 16):
        self.horizon = max(1, int(horizon))
        self.coeff = float(coeff)
        self.max_live = max(1, int(max_live))
        self.chunks: list[tuple[int, np.ndarray]] = []
        self.latest_state: np.ndarray | None = None
        self.latest_observation: dict[str, Any] | None = None
        self.n_added = 0

    def add(
        self,
        origin_step: int,
        chunk: np.ndarray,
        state: np.ndarray | None = None,
        observation: dict[str, Any] | None = None,
    ) -> None:
        chunk = np.asarray(chunk, dtype=np.float32)
        if chunk.ndim != 2:
            chunk = np.atleast_2d(chunk)
        self.chunks.append((int(origin_step), chunk))
        # Keep the list ordered by origin so the newest chunk is always last.
        self.chunks.sort(key=lambda item: item[0])
        if len(self.chunks) > self.max_live:
            del self.chunks[: len(self.chunks) - self.max_live]
        if state is not None:
            self.latest_state = state
        if observation is not None:
            self.latest_observation = observation
        self.n_added += 1

    def prune(self, step: int) -> None:
        """Drop chunks whose executable horizon has passed."""
        self.chunks = [
            (origin, chunk)
            for origin, chunk in self.chunks
            if step - origin < min(self.horizon, chunk.shape[0])
        ]

    def action_for(self, step: int) -> tuple[np.ndarray | None, int, int]:
        """Ensembled action for absolute ``step``, plus (n_voters, newest_age)."""
        self.prune(step)
        actions: list[np.ndarray] = []
        weights: list[float] = []
        newest_age = -1
        for origin, chunk in self.chunks:
            index = step - origin
            if index < 0 or index >= chunk.shape[0]:
                continue
            actions.append(chunk[index])
            weights.append(float(np.exp(-self.coeff * index)))
            newest_age = index if newest_age < 0 else min(newest_age, index)
        if not actions:
            return None, 0, -1
        if self.coeff < 0.0:
            # Blending disabled: honour the freshest chunk only.
            return actions[-1].astype(np.float32), len(actions), newest_age
        weight = np.asarray(weights, dtype=np.float64)
        weight /= weight.sum()
        blended = (np.asarray(actions, dtype=np.float64) * weight[:, None]).sum(axis=0)
        return blended.astype(np.float32), len(actions), newest_age
