"""Dataset layout, camera keys, and Dex1 gripper unit conversion.

Shared by every backend. Legacy datasets use 18 URDF joint values (possibly
with a constant prefix); 16D datasets use 14 arm angles and two Dex1 motor angles.
"""

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from unitree_lerobot.eval_robot.r1a7_common import paths  # noqa: F401  (sys.path side effect)
from unitree_lerobot.eval_robot.utils.r1_a7_urdf_rerun import STATE_DIM, StateLayout

logger = logging.getLogger(__name__)


# --- Dataset layout -------------------------------------------------------
CAMERA_KEYS: tuple[str, ...] = (
    "observation.images.cam_left_high",
    "observation.images.cam_right_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
)
# Wire order of the PC2 four-camera stream, matching record/r1_a7_record.py.
CAMERA_STREAM_ORDER: tuple[str, ...] = (
    "cam_left_high",
    "cam_right_high",
    "cam_left_wrist",
    "cam_right_wrist",
)

ARM_DOF = 14
LEFT_GRIPPER_SLICE = slice(14, 16)
RIGHT_GRIPPER_SLICE = slice(16, 18)

# A7.urdf prismatic limits, same constants the teleop/recording stack uses.
DEX1_SIM_OPEN = 0.0245
DEX1_SIM_CLOSE = -0.02
DEX1_MOTOR_OPEN = 5.0  # radians, matching Dex1.DEX1_MAX_RANGE

MOTOR_FEATURE_NAMES = (
    "kLeftShoulderPitch", "kLeftShoulderRoll", "kLeftShoulderYaw", "kLeftElbow",
    "kLeftWristRoll", "kLeftWristPitch", "kLeftWristYaw",
    "kRightShoulderPitch", "kRightShoulderRoll", "kRightShoulderYaw", "kRightElbow",
    "kRightWristRoll", "kRightWristPitch", "kRightWristYaw",
    "kLeftDex1", "kRightDex1",
)


class MotorGripperLayout(StateLayout):
    """16D motor-radian vectors <-> 18D URDF vectors used by the bridge/viewer.

    The two fingers of each gripper share one prismatic position. An already
    expanded 18D vector is accepted for the bridge's initial-pose interpolation.
    """

    def __init__(self):
        super().__init__(dim=16, offset=0)

    def joint_values(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values).reshape(-1)
        if values.size not in (16, STATE_DIM):
            raise ValueError(f"Expected a 16D motor or 18D URDF vector, got {values.size}D.")
        if not np.all(np.isfinite(values)):
            raise ValueError("R1-A7 state/action contains non-finite values.")
        if values.size == STATE_DIM:
            return values
        fingers = DEX1_SIM_CLOSE + np.clip(values[14:] / DEX1_MOTOR_OPEN, 0, 1) * (
            DEX1_SIM_OPEN - DEX1_SIM_CLOSE
        )
        return np.concatenate((values[:14], np.repeat(fingers, 2)))

    def embed(self, joint_values: np.ndarray, template: np.ndarray | None = None) -> np.ndarray:
        joints = np.asarray(joint_values, dtype=np.float32).reshape(-1)
        if joints.size != STATE_DIM:
            raise ValueError(f"Expected {STATE_DIM} URDF joint values, got {joints.size}.")
        motors = (joints[[14, 16]] - DEX1_SIM_CLOSE) / (
            DEX1_SIM_OPEN - DEX1_SIM_CLOSE
        ) * DEX1_MOTOR_OPEN
        return np.concatenate((joints[:14], motors))


def infer_state_layout(dataset: Any) -> StateLayout:
    """Select the dataset's motor-radian or URDF joint mapping.

    Named 16D datasets store 14 arm angles and two physical Dex1 motor angles.

    ``r1_data_819_144_v3`` and friends store exactly 18 values.
    ``r1a7_8_12_data_73`` stores 22: four leading channels that never move,
    then the same 18 joints. Its feature ``names`` are the generic
    ``state_0 ... state_21``, so the width is the only usable signal.

    The prefix is checked against the dataset statistics: every skipped channel
    must be constant across the whole dataset, because the controlled joints
    are assumed to be the trailing block. A moving prefix means the real layout
    is something this function does not model, and guessing would silently
    drive the arms with the wrong numbers.
    """
    state_dim = int(dataset.meta.features["observation.state"]["shape"][0])
    action_dim = int(dataset.meta.features["action"]["shape"][0])
    if action_dim != state_dim:
        raise ValueError(
            f"observation.state is {state_dim}D but action is {action_dim}D; "
            "this evaluation loop assumes a shared layout."
        )

    if state_dim == 16:
        # Width alone cannot distinguish raw motor angles from other gripper
        # encodings. Require the feature names of the motor-radian exporter.
        for key in ("observation.state", "action"):
            names = dataset.meta.features[key].get("names")
            if names and isinstance(names[0], list):
                names = names[0]
            if names != list(MOTOR_FEATURE_NAMES):
                raise ValueError(f"Unknown 16D {key} joint order/units: {names!r}.")
        logger.info("16D layout: 14 arm radians + left/right Dex1 motor radians (0=closed, 5=open).")
        return MotorGripperLayout()

    layout = StateLayout.infer(state_dim)
    if layout.offset == 0:
        return layout

    moving = []
    for key in ("observation.state", "action"):
        std = np.asarray(dataset.meta.stats[key]["std"], dtype=np.float64)[: layout.offset]
        moving += [i for i, value in enumerate(std) if value > 1e-6]
    if moving:
        raise ValueError(
            f"state/action vectors are {state_dim}D, so dims 0..{layout.offset - 1} "
            f"were treated as a fixed prefix, but dims {sorted(set(moving))} vary across the "
            "dataset. Refusing to guess the joint layout -- check the dataset's feature names."
        )

    logger.info(
        f"Dataset state/action is {state_dim}D: dims 0..{layout.offset - 1} are a constant "
        f"prefix, dims {layout.offset}..{state_dim - 1} are the {STATE_DIM} controlled joints."
    )
    return layout


# --- Gripper unit conversion ----------------------------------------------
def sim_to_closed_ratio(sim_value: float) -> float:
    """URDF prismatic metres -> Dex1 closed ratio (0 = open, 1 = closed)."""
    span = DEX1_SIM_OPEN - DEX1_SIM_CLOSE
    if abs(span) < 1e-9:
        return 0.0
    return float(np.clip((DEX1_SIM_OPEN - float(sim_value)) / span, 0.0, 1.0))


def open_ratio_to_sim(open_ratio: float) -> float:
    """Dex1 normalized state (0 = closed, 1 = open) -> URDF prismatic metres."""
    open_ratio = float(np.clip(open_ratio, 0.0, 1.0))
    return DEX1_SIM_CLOSE + open_ratio * (DEX1_SIM_OPEN - DEX1_SIM_CLOSE)


def load_head_pose(path: str | Path) -> np.ndarray:
    """Read the fixed head pose used while recording; fall back to zeros."""
    try:
        data = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
        pose = np.array([float(data["head_pitch_rad"]), float(data["head_yaw_rad"])])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logger.warning(f"Cannot load head pose file {path}: {exc}. Using zeros.")
        return np.zeros(2)
    logger.info(f"R1-A7 fixed head pose: pitch={pose[0]:+.4f} yaw={pose[1]:+.4f} ({path})")
    return pose
