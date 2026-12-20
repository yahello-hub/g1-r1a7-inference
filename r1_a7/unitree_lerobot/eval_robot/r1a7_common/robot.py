"""Real-robot bridge: arms over ``rt/lowcmd`` plus Dex1 grippers.

Split out of the ACT eval script so PI drives the hardware through
exactly the same path -- including the joint-order check and the delta clamp,
which are the two guards that keep a mis-shaped policy output off the arms.
"""

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from unitree_lerobot.eval_robot.r1a7_common import paths
from unitree_lerobot.eval_robot.r1a7_common.layout import (
    ARM_DOF,
    DEX1_MOTOR_OPEN,
    DEX1_SIM_OPEN,
    MotorGripperLayout,
    LEFT_GRIPPER_SLICE,
    RIGHT_GRIPPER_SLICE,
    load_head_pose,
    open_ratio_to_sim,
    sim_to_closed_ratio,
)
from unitree_lerobot.eval_robot.utils.r1_a7_urdf_rerun import (
    ARM_JOINT_NAMES,
    STATE_DIM,
    StateLayout,
)

logger = logging.getLogger(__name__)


@dataclass
class RobotBridgeConfig:
    """The subset of a backend's CLI config the hardware bridge needs."""

    net: str = "enp49s0"
    control_dt: float = 0.02
    max_joint_delta: float = 0.04
    dry_run: bool = False
    enable_dex1: bool = True
    head_pose_file: str = ""

    # Hold waist yaw at a fixed angle for the whole run. The policies only ever
    # emit the 18 arm/gripper joints, so without this the waist is left to
    # whatever holds it -- and bringing up the bridge calls
    # `release_motion_mode()`, which takes the robot's own controller off it.
    # A waist that drifts under arm reaction torque moves both wrist cameras and
    # the whole task frame, which is exactly what the policy is conditioned on.
    lock_waist: bool = True
    # Target angle in radians, within the URDF's +/-2.618 limit. None => hold
    # wherever the waist is measured at startup, which is normally what you
    # want: the recordings were made with the waist near its own neutral.
    waist_yaw: float | None = None


class R1A7RealRobot:
    """Arms over ``rt/lowcmd`` plus Dex1 grippers.

    ``get_state`` and ``send_action`` speak the dataset's full-width vector
    (16D motor radians, 18D URDF joints, or wider with a constant prefix).
    ``self.layout`` maps actions to the 18 URDF joint values used internally.
    """

    def __init__(self, cfg: RobotBridgeConfig, layout: StateLayout):
        from teleop.robot_control_r1.r1_a7_real import (
            REAL_JOINTS,
            REAL_JOINTS_WITH_WAIST,
            WAIST_LOWER,
            WAIST_UPPER,
            R1A7LowCmdConfig,
            R1A7LowCmdTeleop,
        )

        self.layout = layout
        self.lock_waist = bool(cfg.lock_waist)
        # Both tables start with the same 14 arm joints, so every `[:ARM_DOF]`
        # slice below is unaffected by the choice.
        joints = REAL_JOINTS_WITH_WAIST if self.lock_waist else REAL_JOINTS
        self.REAL_JOINTS = joints
        real_names = [name for name, _, _, _ in joints]
        if real_names[:ARM_DOF] != list(ARM_JOINT_NAMES):
            raise RuntimeError(
                "Low-level arm joint order does not match the dataset state layout.\n"
                f"  lowcmd:  {real_names[:ARM_DOF]}\n"
                f"  dataset: {list(ARM_JOINT_NAMES)}"
            )
        self.real_indices = {name: index for index, (name, _, _, _) in enumerate(joints)}

        config = R1A7LowCmdConfig(
            interface=cfg.net,
            control_dt=cfg.control_dt,
            max_joint_delta=cfg.max_joint_delta,
            enable_motion=not cfg.dry_run,
            no_confirm=True,
        )
        self.bridge = R1A7LowCmdTeleop(config, dict(self.real_indices), joints=joints)
        self.bridge.init_dds()
        # Seeds command_q/target_q from the measured pose, so the waist target
        # below starts from where the waist actually is rather than from 0.
        self.bridge.wait_for_lowstate()

        self.head_pose = load_head_pose(
            cfg.head_pose_file or paths.DEFAULT_HEAD_POSE_PATH
        )
        self._apply_head_pose()

        # Resolve the waist hold before the writer thread starts publishing.
        self.waist_yaw: float | None = None
        if self.lock_waist:
            requested = cfg.waist_yaw
            measured = float(self.bridge.target_q[self.real_indices["waist_yaw_joint"]])
            target = measured if requested is None else float(requested)
            clamped = float(np.clip(target, WAIST_LOWER, WAIST_UPPER))
            if clamped != target:
                logger.warning(
                    f"Requested waist_yaw={target:+.4f} is outside the A7 URDF limit "
                    f"[{WAIST_LOWER:+.3f}, {WAIST_UPPER:+.3f}]; clamping to {clamped:+.4f}."
                )
            self.waist_yaw = clamped
            self._apply_waist_pose()
            source = "measured at startup" if requested is None else "requested"
            logger.info(
                f"Waist yaw locked at {self.waist_yaw:+.4f} rad ({source}), "
                f"motor slot 13, kp=50 kd=3."
            )
        else:
            logger.warning(
                "lock_waist=False: waist yaw is NOT commanded. release_motion_mode() has "
                "already taken the robot's own controller off it, so it is free to drift "
                "under arm reaction torque -- which moves both wrist cameras."
            )

        self.bridge.start()
        logger.info(
            f"R1-A7 lowcmd bridge running at {1.0 / max(cfg.control_dt, 1e-6):.1f} Hz "
            f"(dry_run={cfg.dry_run})"
        )

        self.hand_ctrl = None
        if cfg.enable_dex1 and not cfg.dry_run:
            from teleop.robot_control_r1.eef.dex1.dex1 import Dex1

            self.hand_ctrl = Dex1()
            logger.info("Dex1 gripper controller started.")
        elif cfg.enable_dex1:
            logger.info("Dry run: Dex1 gripper controller not started.")

    def _apply_head_pose(self) -> None:
        target = self.bridge.target_q.copy()
        target[self.real_indices["head_pitch_joint"]] = float(self.head_pose[0])
        target[self.real_indices["head_yaw_joint"]] = float(self.head_pose[1])
        with self.bridge.lock:
            self.bridge.target_q[:] = target

    def _apply_waist_pose(self) -> None:
        if self.waist_yaw is None:
            return
        with self.bridge.lock:
            self.bridge.target_q[self.real_indices["waist_yaw_joint"]] = self.waist_yaw

    def get_state(self) -> np.ndarray:
        """Measured state in dataset units and dataset width."""
        joints = np.zeros(STATE_DIM, dtype=np.float32)
        with self.bridge.lock:
            message = self.bridge.low_state
            if message is None:
                joints[:ARM_DOF] = self.bridge.command_q[:ARM_DOF]
            else:
                joints[:ARM_DOF] = [
                    float(message.motor_state[idl_index].q)
                    for _, idl_index, _, _ in self.REAL_JOINTS[:ARM_DOF]
                ]

        if isinstance(self.layout, MotorGripperLayout):
            # Match get_record_data(): preserve physical feedback, including
            # small excursions beyond 0..5 rad. Normalized feedback clips it.
            motors = [DEX1_MOTOR_OPEN, DEX1_MOTOR_OPEN]
            if self.hand_ctrl is not None:
                left, right = self.hand_ctrl.get_raw_hand_states()
                motors = [float(left[0]), float(right[0])]
            return np.concatenate((joints[:ARM_DOF], np.asarray(motors, dtype=np.float32)))

        left_sim = right_sim = DEX1_SIM_OPEN
        if self.hand_ctrl is not None:
            try:
                left_state, right_state = self.hand_ctrl.get_hand_states()
                left_sim = open_ratio_to_sim(float(left_state[0]))
                right_sim = open_ratio_to_sim(float(right_state[0]))
            except Exception as exc:  # a hand read must never kill the loop
                logger.warning(f"Dex1 state read failed: {exc}")
        joints[LEFT_GRIPPER_SLICE] = left_sim
        joints[RIGHT_GRIPPER_SLICE] = right_sim
        # Widen to the dataset layout; the skipped prefix is constant-zero in
        # every dataset this layout accepts, which infer_state_layout verifies.
        return self.layout.embed(joints)

    def send_action(self, action: np.ndarray) -> None:
        # Raises if the width is neither the dataset's nor a bare 18, which is
        # the guard that keeps a mis-shaped policy output off the hardware.
        joints = self.layout.joint_values(
            np.asarray(action, dtype=np.float64).reshape(-1)
        ).astype(np.float64)

        target = self.bridge.target_q.copy()
        target[:ARM_DOF] = joints[:ARM_DOF]
        target[self.real_indices["head_pitch_joint"]] = float(self.head_pose[0])
        target[self.real_indices["head_yaw_joint"]] = float(self.head_pose[1])
        # Re-assert every step: the policy's action only covers the 18 arm and
        # gripper joints, so the waist would otherwise be whatever was left in
        # target_q.
        if self.waist_yaw is not None:
            target[self.real_indices["waist_yaw_joint"]] = self.waist_yaw
        with self.bridge.lock:
            self.bridge.target_q[:] = target

        if self.hand_ctrl is not None:
            self.hand_ctrl.set_gripper_ratios(
                sim_to_closed_ratio(joints[LEFT_GRIPPER_SLICE.start]),
                sim_to_closed_ratio(joints[RIGHT_GRIPPER_SLICE.start]),
            )

    def move_to(self, action: np.ndarray, duration_s: float) -> None:
        """Ramp from the measured pose to ``action`` before the policy starts."""
        goal = self.layout.joint_values(
            np.asarray(action, dtype=np.float64).reshape(-1)
        ).astype(np.float64)
        start = self.layout.joint_values(self.get_state()).astype(np.float64)
        steps = max(1, int(duration_s * 50.0))
        logger.info(
            f"Moving to the initial pose over {duration_s:.1f}s "
            f"(max arm delta {float(np.max(np.abs(goal[:ARM_DOF] - start[:ARM_DOF]))):.3f} rad)"
        )
        import time

        for step_index in range(steps):
            alpha = (step_index + 1) / steps
            self.send_action(start * (1.0 - alpha) + goal * alpha)
            time.sleep(0.02)

    def stop(self) -> None:
        if self.hand_ctrl is not None:
            try:
                self.hand_ctrl.stop()
            except Exception as exc:
                logger.warning(f"Dex1 shutdown failed: {exc}")
        self.bridge.stop()
        logger.info("R1-A7 lowcmd bridge stopped.")
