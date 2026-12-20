"""Output-side smoothing: suppress per-frame noise *inside* an action chunk.

This is orthogonal to the temporal ensemble in ``buffer.py``:

  ``ActionChunkBuffer``  blends *overlapping chunks*, so it fixes the step
                         change at a chunk boundary (the seam).
  ``ActionSmoother``     filters *every published frame*, so it fixes the
                         high-frequency noise a single chunk already contains.

The yahellovo R1-A7 runtime smooths arm targets and excludes Dex1 grippers
by default. Filtering an open or close command can delay the grasp by
several frames.
"""

import logging
from dataclasses import dataclass

import numpy as np

from unitree_lerobot.eval_robot.r1a7_common.layout import (
    LEFT_GRIPPER_SLICE,
    RIGHT_GRIPPER_SLICE,
)

logger = logging.getLogger(__name__)


@dataclass
class SmootherConfig:
    """Per-group first-order low-pass coefficients.

    ``alpha`` is the weight of the *new* sample: ``out = prev + alpha*(new-prev)``.
    1.0 disables filtering (output == input); smaller is smoother and laggier.
    The lag of a first-order filter is about ``(1-alpha)/alpha`` samples, so at
    30Hz alpha=0.5 costs ~33ms and alpha=0.25 costs ~100ms.
    """

    # Applied to the 14 arm joints.
    arm_alpha: float = 1.0
    # Applied to the 4 Dex1 finger values. None => follow arm_alpha, which is
    # the historical behaviour of the engine's single `action_smoothing_alpha`.
    # Set to 1.0 to leave the grippers unfiltered, which is what a grasping task
    # wants (see the module docstring).
    gripper_alpha: float | None = None

    def enabled(self) -> bool:
        return self.arm_alpha < 1.0 or (
            self.gripper_alpha is not None and self.gripper_alpha < 1.0
        )


class ActionSmoother:
    """Stateful per-group EMA over the published action stream.

    Operates on full-width dataset vectors and slices through the layout, so a
    22D dataset (constant prefix + the 18 controlled joints) is filtered on the
    right columns and its prefix passes through untouched.
    """

    def __init__(self, cfg: SmootherConfig, layout):
        self.cfg = cfg
        self.layout = layout
        self._prev: np.ndarray | None = None

        offset = int(layout.offset)
        arm_alpha = float(np.clip(cfg.arm_alpha, 0.0, 1.0))
        gripper_alpha = (
            arm_alpha
            if cfg.gripper_alpha is None
            else float(np.clip(cfg.gripper_alpha, 0.0, 1.0))
        )

        # One alpha per column of the full-width vector. Columns outside the 18
        # controlled joints get 1.0, i.e. passed straight through: the constant
        # prefix carries no trajectory to filter.
        self.alpha = np.ones(int(layout.dim), dtype=np.float32)
        self.alpha[offset : offset + 14] = arm_alpha
        for gripper in (LEFT_GRIPPER_SLICE, RIGHT_GRIPPER_SLICE):
            self.alpha[offset + gripper.start : offset + gripper.stop] = gripper_alpha

        self.arm_alpha = arm_alpha
        self.gripper_alpha = gripper_alpha
        logger.info(
            f"Action smoother: arm_alpha={arm_alpha} gripper_alpha={gripper_alpha} "
            f"(1.0 = unfiltered)"
        )

    def __call__(self, action: np.ndarray) -> np.ndarray:
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if self._prev is None:
            # Nothing to blend against; seed the filter so the first published
            # action is the policy's own rather than a ramp from zero.
            self._prev = action.copy()
            return action
        out = self._prev + self.alpha * (action - self._prev)
        self._prev = out
        return out

    def reset(self) -> None:
        self._prev = None
