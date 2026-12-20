"""OpenPI live control loop for G1, direct DDS and FSM 505."""
from __future__ import annotations

import json
import logging
import os
import random
import select
import sys
import termios
import threading
import time
import tty
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import zmq

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

_PIN_IMPORT_ERROR = None
PicoRerunLogger = None

# Action / state dimensions. Checkpoints in this project use either a 29D
# joint-only body state (41D total) or root7+joints29 (48D total).
STATE_DIM      = 41
ACTION_DIM     = 94
SMPL_FRAME_DIM = 82
HAND_DIM       = 12

# SMPL-24 keypoint order used by the pico_smpl 82D bridge contract.
SMPL_JOINT_NAMES = (
    "Pelvis", "Left_Hip", "Right_Hip", "Spine1", "Left_Knee", "Right_Knee",
    "Spine2", "Left_Ankle", "Right_Ankle", "Spine3", "Left_Foot", "Right_Foot",
    "Neck", "Left_Collar", "Right_Collar", "Head", "Left_Shoulder", "Right_Shoulder",
    "Left_Elbow", "Right_Elbow", "Left_Wrist", "Right_Wrist", "Left_Hand", "Right_Hand",
)
SMPL_PARENT = (
    -1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8,
    9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21,
)


class _BuiltinPicoRerunLogger:
    """Dependency-light live Rerun view used when the legacy Pinocchio logger is absent."""

    def __init__(self, cfg):
        import rerun as rr
        import rerun.blueprint as rrb

        self.rr = rr
        blueprint = rrb.Blueprint(
            rrb.Horizontal(
                rrb.Vertical(
                    rrb.Spatial2DView(origin="camera/head", name="Head camera"),
                    rrb.Spatial2DView(origin="camera/wrist", name="Wrist camera"),
                    name="Live cameras",
                ),
                rrb.Vertical(
                    rrb.Spatial3DView(origin="scene", name="Predicted SMPL"),
                    rrb.TimeSeriesView(origin="plots/live", name="Live policy / robot state"),
                    name="OpenPI inference",
                ),
                column_shares=[1.0, 1.25],
            ),
            collapse_panels=True,
        )
        rr.init("OpenPI_pi05_Live_Inference", default_blueprint=blueprint)
        rr.spawn(
            default_blueprint=blueprint,
            memory_limit=getattr(cfg, "rerun_memory_limit", "400MB"),
        )
        rr.log("scene", rr.ViewCoordinates.RIGHT_HAND_Y_UP, static=True)
        rr.log(
            "metadata/live",
            rr.TextDocument(
                "# OpenPI pi0.5 live inference\n\n"
                "Red skeleton: predicted 82D SMPL action. Robot commands are not sent in `--dry-run`."
            ),
            static=True,
        )

    def log_step(self, *, frame_idx, images, pose_82d, gmr_qpos, buttons, g1_body_state):
        rr = self.rr
        rr.set_time_sequence("frame", int(frame_idx))
        pose = np.asarray(pose_82d, dtype=np.float64).reshape(-1)
        if pose.size >= 72:
            points = pose[:72].reshape(24, 3)
            bones = [
                [points[parent], points[child]]
                for child, parent in enumerate(SMPL_PARENT)
                if parent >= 0
            ]
            rr.log(
                "scene/prediction/points",
                rr.Points3D(points, colors=[240, 70, 70], radii=0.014, labels=SMPL_JOINT_NAMES),
            )
            rr.log(
                "scene/prediction/bones",
                rr.LineStrips3D(bones, colors=[240, 70, 70], radii=0.005),
            )
        for name, image in images.items():
            if image is not None:
                rr.log(f"camera/{name}", rr.Image(np.asarray(image)).compress(jpeg_quality=80))
        joints = np.asarray(g1_body_state.get("joint_pos", []), dtype=np.float64).reshape(-1)
        for dim, value in enumerate(joints[:29]):
            rr.log(f"plots/live/measured_joint_{dim:02d}", rr.Scalar(float(value)))
        for dim, value in enumerate(pose[76:82]):
            rr.log(f"plots/live/predicted_wrist_{dim:02d}", rr.Scalar(float(value)))


if PicoRerunLogger is None:
    PicoRerunLogger = _BuiltinPicoRerunLogger


def set_inference_seed(seed: int) -> None:
    """Make the diffusion sampling path reproducible across local tests."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _make_rerun_cfg(frequency: float, rerun_memory_limit: str):
    return SimpleNamespace(
        frequency=float(frequency),
        rerun_fps=float(frequency),
        rerun_memory_limit=rerun_memory_limit,
        rerun_history=300,
        log_state_dims=0,
        log_action_dims=0,
        log_images=True,
        log_smpl=True,
        log_g1_debug=True,
    )


def normalize_quat_wxyz(quat: np.ndarray) -> np.ndarray:
    """Return a normalized wxyz quaternion; keep input if norm is invalid."""
    q = np.asarray(quat, dtype=np.float64).copy()
    norm = np.linalg.norm(q)
    return q / norm if norm > 1e-6 else q


def slerp_quat_wxyz(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    """Spherical interpolation for wxyz quaternions."""
    alpha = float(np.clip(alpha, 0.0, 1.0))
    q0 = normalize_quat_wxyz(q0)
    q1 = normalize_quat_wxyz(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    dot = float(np.clip(dot, -1.0, 1.0))
    if dot > 0.9995:
        return normalize_quat_wxyz((1.0 - alpha) * q0 + alpha * q1)
    theta_0 = np.arccos(dot)
    sin_theta_0 = np.sin(theta_0)
    theta = theta_0 * alpha
    s0 = np.sin(theta_0 - theta) / sin_theta_0
    s1 = np.sin(theta) / sin_theta_0
    return normalize_quat_wxyz(s0 * q0 + s1 * q1)


def blend_action94(from_action: np.ndarray, to_action: np.ndarray, alpha: float) -> np.ndarray:
    """
    Blend two 94D SMPL actions like wbc_505_smpl_cpp's blendPose82:
    linear for all dims, normalized lerp for body quaternion [72:76].
    """
    alpha = float(np.clip(alpha, 0.0, 1.0))
    out = (1.0 - alpha) * np.asarray(from_action, dtype=np.float64) + alpha * np.asarray(to_action, dtype=np.float64)
    out[72:76] = slerp_quat_wxyz(
        np.asarray(from_action, dtype=np.float64)[72:76],
        np.asarray(to_action, dtype=np.float64)[72:76],
        alpha,
    )
    return out


class LiveActionSafetyFilter:
    """Stabilize absolute 94D SMPL targets before they reach FSM 505.

    Pelvis ``[0:3]`` is a local centre-of-mass / balance target, not world
    odometry.  It must therefore be filtered as its own group; a pelvis
    correction must never be added to all 24 keypoints as a common world
    translation.

    ``root_mode='lock'`` is a stationary diagnostic mode which freezes the
    first predicted pelvis target and root quaternion for the FSM session.
    Normal deployment uses ``filtered`` so policy-induced weight shifts and
    limited steps remain possible.
    """

    _TORSO_POINT_INDICES = (3, 6, 9, 12, 13, 14, 15)
    _ARM_POINT_INDICES = (16, 17, 18, 19, 20, 21, 22, 23)
    _LEG_POINT_INDICES = (1, 2, 4, 5, 7, 8, 10, 11)

    def __init__(
        self,
        *,
        root_mode: str = "policy",
        pelvis_ema_prev: float = 0.88,
        torso_ema_prev: float = 0.70,
        root_ema_prev: float = 0.80,
        arm_ema_prev: float = 0.78,
        leg_ema_prev: float = 0.82,
        wrist_ema_prev: float = 0.75,
        max_joint_step: float = 0.04,
        max_wrist_step: float = 0.12,
        max_root_step: float = 0.01,
        max_root_rot_deg: float = 3.0,
        max_hand_step: float = 0.10,
    ):
        if root_mode not in {"lock", "filtered", "policy"}:
            raise ValueError(f"Unsupported root_mode={root_mode!r}")
        self.root_mode = root_mode
        self.pelvis_ema_prev = float(np.clip(pelvis_ema_prev, 0.0, 0.999))
        self.torso_ema_prev = float(np.clip(torso_ema_prev, 0.0, 0.999))
        self.root_ema_prev = float(np.clip(root_ema_prev, 0.0, 0.999))
        self.arm_ema_prev = float(np.clip(arm_ema_prev, 0.0, 0.999))
        self.leg_ema_prev = float(np.clip(leg_ema_prev, 0.0, 0.999))
        self.wrist_ema_prev = float(np.clip(wrist_ema_prev, 0.0, 0.999))
        self.max_joint_step = max(0.0, float(max_joint_step))
        self.max_wrist_step = max(0.0, float(max_wrist_step))
        self.max_root_step = max(0.0, float(max_root_step))
        self.max_root_rot_rad = np.radians(max(0.0, float(max_root_rot_deg)))
        self.max_hand_step = max(0.0, float(max_hand_step))
        self._prev: np.ndarray | None = None
        self._root_xyz: np.ndarray | None = None
        self._root_quat: np.ndarray | None = None
        self._seed_hand: np.ndarray | None = None
        self._limited_ticks = 0
        self._limited_groups: dict[str, int] = {}

    def reset(self, hand_state: np.ndarray | None = None) -> None:
        self._prev = None
        self._root_xyz = None
        self._root_quat = None
        self._seed_hand = None
        if hand_state is not None:
            hand = np.asarray(hand_state, dtype=np.float64).reshape(-1)
            if hand.size == HAND_DIM and np.all(np.isfinite(hand)):
                self._seed_hand = np.clip(hand, 0.0, 1.0)
        self._limited_ticks = 0
        self._limited_groups = {
            "pelvis": 0,
            "torso": 0,
            "arms": 0,
            "legs": 0,
            "root_rot": 0,
            "wrist": 0,
            "hand": 0,
        }

    @staticmethod
    def _limit_quat(q0: np.ndarray, q1: np.ndarray, max_rad: float) -> np.ndarray:
        q0 = normalize_quat_wxyz(q0)
        q1 = normalize_quat_wxyz(q1)
        dot = float(np.clip(abs(np.dot(q0, q1)), -1.0, 1.0))
        angle = 2.0 * np.arccos(dot)
        if max_rad <= 0.0 or angle <= max_rad:
            return q1
        return slerp_quat_wxyz(q0, q1, max_rad / max(angle, 1e-9))

    def __call__(self, action: np.ndarray) -> np.ndarray:
        out = np.asarray(action, dtype=np.float64).reshape(-1).copy()
        if out.size != ACTION_DIM or not np.all(np.isfinite(out)):
            raise ValueError(f"Expected one finite {ACTION_DIM}D action, got shape={out.shape}")

        points = out[:72].reshape(24, 3)
        quat_norm = float(np.linalg.norm(out[72:76]))
        if quat_norm < 1e-6:
            if self._prev is None:
                raise ValueError("First SMPL action has a degenerate root quaternion")
            logger.warning("[ActionFilter] held previous root quaternion after degenerate prediction")
            out[72:76] = self._prev[72:76]
        else:
            out[72:76] = normalize_quat_wxyz(out[72:76])
        if self._root_xyz is None:
            self._root_xyz = points[0].copy()
            self._root_quat = out[72:76].copy()
            logger.info(
                "[ActionFilter] root_mode=%s anchor_xyz=%s anchor_quat=%s",
                self.root_mode,
                np.array2string(self._root_xyz, precision=3),
                np.array2string(self._root_quat, precision=3),
            )

        limited = False
        if self.root_mode == "lock":
            points[0] = self._root_xyz
            out[72:76] = self._root_quat

        if self._prev is not None:
            prev = self._prev
            prev_points = prev[:72].reshape(24, 3)

            # Match the repository's established output-smoother grouping:
            # strongly smooth the low-frequency balance target, moderately
            # smooth the torso, and leave arms/legs responsive.
            a = self.pelvis_ema_prev
            points[0] = a * prev_points[0] + (1.0 - a) * points[0]
            a = self.torso_ema_prev
            for idx in self._TORSO_POINT_INDICES:
                points[idx] = a * prev_points[idx] + (1.0 - a) * points[idx]
            a = self.arm_ema_prev
            for idx in self._ARM_POINT_INDICES:
                points[idx] = a * prev_points[idx] + (1.0 - a) * points[idx]
            a = self.leg_ema_prev
            for idx in self._LEG_POINT_INDICES:
                points[idx] = a * prev_points[idx] + (1.0 - a) * points[idx]
            out[72:76] = slerp_quat_wxyz(
                prev[72:76], out[72:76], 1.0 - self.root_ema_prev
            )
            out[76:82] = (
                self.wrist_ema_prev * prev[76:82]
                + (1.0 - self.wrist_ema_prev) * out[76:82]
            )

            if self.root_mode == "filtered":
                pelvis_delta = points[0] - prev_points[0]
                clipped = np.clip(pelvis_delta, -self.max_root_step, self.max_root_step)
                if not np.allclose(clipped, pelvis_delta):
                    points[0] = prev_points[0] + clipped
                    limited = True
                    self._limited_groups["pelvis"] += 1

            for label, sl, limit in (
                ("body", slice(0, 72), self.max_joint_step),
                ("wrist", slice(76, 82), self.max_wrist_step),
                ("hand", slice(82, 94), self.max_hand_step),
            ):
                if limit <= 0.0:
                    continue
                delta = out[sl] - prev[sl]
                clipped = np.clip(delta, -limit, limit)
                if not np.allclose(delta, clipped):
                    out[sl] = prev[sl] + clipped
                    limited = True
                    if label == "body":
                        exceeded = (np.abs(delta) > limit).reshape(24, 3)
                        groups = {
                            "pelvis": (0,),
                            "torso": self._TORSO_POINT_INDICES,
                            "arms": self._ARM_POINT_INDICES,
                            "legs": self._LEG_POINT_INDICES,
                        }
                        for group, indices in groups.items():
                            if np.any(exceeded[list(indices)]):
                                self._limited_groups[group] += 1
                    else:
                        self._limited_groups[label] += 1
            filtered_quat = self._limit_quat(
                prev[72:76], out[72:76], self.max_root_rot_rad
            )
            limited |= not np.allclose(filtered_quat, out[72:76])
            if not np.allclose(filtered_quat, out[72:76]):
                self._limited_groups["root_rot"] += 1
            out[72:76] = filtered_quat
        elif self._seed_hand is not None and self.max_hand_step > 0.0:
            # Body has no reliable 29D-joint -> 82D-SMPL inverse mapping, but
            # the hand is already observed in the same 12D space.  Protect its
            # first command from a full-range jump.
            hand_delta = out[82:94] - self._seed_hand
            clipped = np.clip(hand_delta, -self.max_hand_step, self.max_hand_step)
            if not np.allclose(hand_delta, clipped):
                out[82:94] = self._seed_hand + clipped
                limited = True
                self._limited_groups["hand"] += 1

        if self.root_mode == "lock":
            points = out[:72].reshape(24, 3)
            points[0] = self._root_xyz
            out[72:76] = self._root_quat

        out[82:94] = np.clip(out[82:94], 0.0, 1.0)
        out[72:76] = normalize_quat_wxyz(out[72:76])
        self._prev = out.copy()
        if limited:
            self._limited_ticks += 1
            if self._limited_ticks == 1 or self._limited_ticks % 60 == 0:
                logger.warning(
                    "[ActionFilter] limited_ticks=%d groups=%s",
                    self._limited_ticks,
                    self._limited_groups,
                )
        return out


# ==============================================================================
# Thread-safe action buffer
# ==============================================================================

class RTCActionBuffer:
    """Thread-safe receding-horizon queue with an atomic RTC splice."""

    def __init__(self):
        self._lock  = threading.Lock()
        self._queue: deque[np.ndarray] = deque()

    def replace(self, chunk) -> None:
        with self._lock:
            self._queue.clear()
            for a in chunk:
                self._queue.append(a)

    def replace_crossfade(self, chunk, blend_frames: int) -> tuple[int, float, float]:
        """Atomically splice a new aligned plan against the old future queue.

        The old and new frames are compared at the same future tick.  A
        smoothstep crossfade preserves the old plan at the beginning and is
        exactly on the new plan at the end of the overlap.  This avoids the
        position/velocity corner caused by blending every new frame from one
        static last-published pose.

        Returns ``(n_blended, raw_first_gap, blended_first_gap)`` for telemetry.
        """
        new = np.asarray(chunk, dtype=np.float64)
        if new.ndim != 2 or (new.shape[1] if new.size else ACTION_DIM) != ACTION_DIM:
            raise ValueError(f"Expected RTC chunk shape (T,{ACTION_DIM}), got {new.shape}")
        with self._lock:
            old = list(self._queue)
            out = new.copy()
            n = min(max(0, int(blend_frames)), len(old), len(out))
            raw_gap = 0.0
            blended_gap = 0.0
            if old and len(out):
                old0 = np.asarray(old[0], dtype=np.float64)
                raw_gap = float(np.max(np.abs(out[0, :72] - old0[:72])))
            for i in range(n):
                rho = float(i + 1) / float(n)
                alpha = rho * rho * (3.0 - 2.0 * rho)  # smoothstep
                out[i] = blend_action94(old[i], out[i], alpha)
            if old and len(out):
                blended_gap = float(
                    np.max(np.abs(out[0, :72] - np.asarray(old[0], dtype=np.float64)[:72]))
                )
            self._queue.clear()
            self._queue.extend(out)
            return n, raw_gap, blended_gap

    def pop(self) -> np.ndarray | None:
        with self._lock:
            return self._queue.popleft() if self._queue else None

    def size(self) -> int:
        with self._lock:
            return len(self._queue)

# ==============================================================================
# Image stream (ZMQ stitched stream; policy uses the checkpoint's camera subset)
# ==============================================================================

class ImageStream:
    HEAD_SHAPE  = (480, 1280, 3)
    WRIST_SHAPE = (480, 1280, 3)

    def __init__(self, server_address: str = "192.168.123.164", port: int = 5555):
        import zmq
        self._head  = np.zeros(self.HEAD_SHAPE,  dtype=np.uint8)
        self._wrist = np.zeros(self.WRIST_SHAPE, dtype=np.uint8)
        self._lock  = threading.Lock()
        self._ready = threading.Event()
        self._stop  = threading.Event()
        self._last_frame_time = 0.0

        self._ctx = zmq.Context()
        sock = self._ctx.socket(zmq.SUB)
        sock.connect(f"tcp://{server_address}:{port}")
        sock.setsockopt(zmq.SUBSCRIBE, b"")
        sock.setsockopt(zmq.RCVHWM, 2)
        sock.setsockopt(zmq.RCVTIMEO, 200)
        sock.setsockopt(zmq.LINGER, 0)
        self._sock = sock
        self._thread = threading.Thread(target=self._loop, daemon=True, name="ImgStream")
        self._thread.start()
        logger.info("ImageStream → tcp://%s:%d", server_address, port)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                raw = self._sock.recv(flags=0)
            except zmq.Again:
                continue
            except Exception:
                if not self._stop.is_set():
                    time.sleep(0.002)
                continue
            arr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            if arr is None:
                continue
            h, w = arr.shape[:2]
            with self._lock:
                if w == 2560 and h == 480:
                    self._head[:]  = arr[:, :1280]
                    self._wrist[:] = arr[:, 1280:]
                elif w == 1280 and h == 960:
                    self._head[:]  = arr[:480, :]
                    self._wrist[:] = arr[480:, :]
                else:
                    continue
            self._ready.set()
            self._last_frame_time = time.monotonic()

    def wait_for_data(self, timeout: float = 10.0) -> bool:
        return self._ready.wait(timeout=timeout)

    def get_images(self) -> tuple[np.ndarray, np.ndarray]:
        with self._lock:
            return self._head.copy(), self._wrist.copy()

    def age(self) -> float:
        if self._last_frame_time <= 0:
            return float("inf")
        return time.monotonic() - self._last_frame_time

    def shutdown(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)
        self._sock.close(linger=0)
        self._ctx.term()

# ==============================================================================
# Observation builder
# ==============================================================================

def build_observation(
    head_img:   np.ndarray,
    wrist_img:  np.ndarray,
    joint_pos:  np.ndarray,
    hand_state: np.ndarray,
    lang_instruction: str,
    root_xyz: np.ndarray | None = None,
    imu_quat: np.ndarray | None = None,
) -> dict:
    head_rgb = cv2.cvtColor(head_img, cv2.COLOR_BGR2RGB)
    wrist_rgb = cv2.cvtColor(wrist_img, cv2.COLOR_BGR2RGB)
    return {
        "video": {"head": head_rgb, "wrist": wrist_rgb},
        "state": joint_pos[:29].astype(np.float32),
        "hand": hand_state[:HAND_DIM].astype(np.float32),
        "imu": np.asarray(
            [1.0, 0.0, 0.0, 0.0] if imu_quat is None else imu_quat,
            dtype=np.float32,
        ),
        "xyz": np.asarray(
            [0.0, 0.0, 0.78866148] if root_xyz is None else root_xyz,
            dtype=np.float32,
        ),
        "lang": lang_instruction,
    }


# ==============================================================================
# Direct wired DDS transport adapters
# ==============================================================================

class _DirectLowStateAdapter:
    """Expose wired lowstate plus episode-relative locomotion odometry.

    ``rt/odommodestate`` supplies world-frame x/y and absolute body height.
    At the beginning of FSM 505, x/y are zeroed and rotated by the inverse of
    the initial IMU yaw.  This matches the 48D recording convention: planar
    displacement in the rollout's initial body frame, with absolute z.
    """

    def __init__(self):
        from act_base import LowStateReader as DDSLowStateReader
        from unitree_sdk2py.core.channel import ChannelSubscriber
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_

        self._reader = DDSLowStateReader()
        self._odom_lock = threading.Lock()
        self._odom_received = threading.Event()
        self._odom_world_xyz: np.ndarray | None = None
        self._odom_ref_xy: np.ndarray | None = None
        self._odom_ref_yaw: float | None = None
        self._root_xyz = np.array([0.0, 0.0, 0.78866148], dtype=np.float64)
        self._odom_last_received_time = 0.0
        # Keep the subscriber alive for the entire deployment process.
        self._odom_sub = ChannelSubscriber("rt/odommodestate", SportModeState_)
        self._odom_sub.Init(self._odom_callback, 10)
        logger.info("Direct DDS odometry subscribed: rt/odommodestate")

    @staticmethod
    def _yaw_from_wxyz(quat: np.ndarray) -> float:
        q = normalize_quat_wxyz(np.asarray(quat, dtype=np.float64))
        if q.shape != (4,) or not np.all(np.isfinite(q)) or np.linalg.norm(q) < 1e-6:
            raise ValueError("invalid IMU quaternion")
        w, x, y, z = q
        return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))

    def _update_relative_root_locked(self) -> None:
        if self._odom_world_xyz is None:
            return
        if self._odom_ref_xy is None or self._odom_ref_yaw is None:
            self._odom_ref_xy = self._odom_world_xyz[:2].copy()
            self._odom_ref_yaw = self._yaw_from_wxyz(self._reader.raw_imu_quat)
        dx, dy = self._odom_world_xyz[:2] - self._odom_ref_xy
        # Equivalent to Rz(-initial_yaw) @ [dx, dy], as used while recording.
        c = float(np.cos(self._odom_ref_yaw))
        s = float(np.sin(self._odom_ref_yaw))
        self._root_xyz[:] = [c * dx + s * dy, -s * dx + c * dy, self._odom_world_xyz[2]]

    def _odom_callback(self, msg) -> None:
        try:
            position = np.asarray(msg.position, dtype=np.float64).reshape(-1)
            if position.size < 2:
                return
            root = np.array([position[0], position[1], float(msg.body_height)], dtype=np.float64)
            if not np.all(np.isfinite(root)):
                return
        except (AttributeError, IndexError, TypeError, ValueError):
            return
        with self._odom_lock:
            self._odom_world_xyz = root
            self._odom_last_received_time = time.monotonic()
            try:
                self._update_relative_root_locked()
            except ValueError:
                return
        self._odom_received.set()

    def wait_for_data(self, timeout: float = 5.0) -> bool:
        return self._reader.wait_for_data(timeout)

    @property
    def joint_pos(self) -> np.ndarray:
        return self._reader.joint_pos

    @property
    def imu_quat(self) -> np.ndarray:
        return self._reader.imu_quat

    def reset_imu_reference(self) -> None:
        # Capture the absolute attitude before LowStateReader makes its public
        # quaternion episode-relative.
        raw_imu = self._reader.raw_imu_quat
        initial_yaw = self._yaw_from_wxyz(raw_imu)
        self._reader.reset_imu_reference()
        with self._odom_lock:
            if self._odom_world_xyz is not None:
                self._odom_ref_xy = self._odom_world_xyz[:2].copy()
                self._odom_ref_yaw = initial_yaw
                self._root_xyz[:] = [0.0, 0.0, self._odom_world_xyz[2]]
        logger.info(
            "Odometry root reference reset: xy=[0, 0], z=%.4f, initial_yaw=%.1fdeg",
            float(self._root_xyz[2]),
            float(np.degrees(initial_yaw)),
        )

    def wait_for_root(self, timeout: float = 5.0) -> bool:
        return self._odom_received.wait(timeout=timeout)

    @property
    def root_xyz(self) -> np.ndarray:
        with self._odom_lock:
            return self._root_xyz.copy()

    def root_age(self) -> float:
        with self._odom_lock:
            received_time = self._odom_last_received_time
        if received_time <= 0:
            return float("inf")
        return time.monotonic() - received_time

    def body_state(self) -> dict:
        return {
            "joint_pos": self.joint_pos,
            "imu_quat": self.imu_quat,
            "root_xyz": self.root_xyz.astype(np.float32),
            "received": True,
            "timestamp": time.time(),
        }

    def age(self) -> float:
        return self._reader.age()

    def shutdown(self) -> None:
        # unitree_sdk2py owns the DDS subscriber lifetime.
        return


class _DirectFSMSmplAdapter:
    """Direct DDS publisher used by the wired client (no ZMQ bridge)."""

    def __init__(self):
        from act_base import FSMSmplPublisher as DDSFSMSmplPublisher

        self._publisher = DDSFSMSmplPublisher()

    def switch_fsm(self, fsm_id: int) -> bool:
        return self._publisher.switch_fsm(fsm_id)

    def publish_smpl(self, smpl_82d: np.ndarray) -> None:
        self._publisher.publish_smpl(smpl_82d)

    def stop(self) -> None:
        self._publisher.stop()

    def shutdown(self) -> None:
        return


class _DirectHandAdapter:
    """Direct DDS hand controller with the bridge-compatible lifecycle API."""

    def __init__(self, eef_type: str):
        from act_base import HandController as DDSHandController
        from hand_mapping import make_hand_map

        self._controller = DDSHandController(eef_type)
        self._hand_map = make_hand_map(eef_type)

    def prepare_cmd(self, hand_cmd: np.ndarray) -> np.ndarray:
        """Convert checkpoint fig6d to the established hardware ordering."""
        return np.asarray(self._hand_map(hand_cmd), dtype=np.float64)

    def send_cmd(self, hand_cmd: np.ndarray) -> None:
        self._controller.send_cmd(hand_cmd)

    def get_hand_state(self) -> np.ndarray:
        return self._controller.get_hand_state()

    def switch_fsm(self, fsm_id: int) -> bool:
        # The hand controller uses its own DDS topics and has no locomotion FSM.
        return True

    def shutdown(self) -> None:
        return


class _DryRunFSMSmpl:
    """Strictly inert publisher used by direct-DDS --dry-run."""

    def switch_fsm(self, fsm_id: int) -> bool:
        logger.warning("Dry-run blocked FSM switch to %d", fsm_id)
        return False

    def publish_smpl(self, smpl_82d: np.ndarray) -> None:
        return

    def stop(self) -> None:
        return

    def shutdown(self) -> None:
        return


class _DryRunHand:
    """Strictly inert 12D hand state/command adapter."""

    def __init__(self, eef_type: str = "none"):
        from hand_mapping import make_hand_map

        self._hand_map = make_hand_map(eef_type)

    def prepare_cmd(self, hand_cmd: np.ndarray) -> np.ndarray:
        return np.asarray(self._hand_map(hand_cmd), dtype=np.float64)

    def send_cmd(self, hand_cmd: np.ndarray) -> None:
        return

    def get_hand_state(self) -> np.ndarray:
        return np.zeros(HAND_DIM, dtype=np.float64)

    def switch_fsm(self, fsm_id: int) -> bool:
        return True

    def shutdown(self) -> None:
        return

def _getch_nonblock() -> str | None:
    if select.select([sys.stdin], [], [], 0)[0]:
        return sys.stdin.read(1)
    return None


# ==============================================================================
# Main evaluation system
# ==============================================================================

class EvalSystemSMPL:
    """Control a G1 using the supplied OpenPI policy adapter."""
    def __init__(
        self,
        model_path:         str,
        server_address:     str   = "192.168.123.164",
        image_port:         int   = 5555,
        frequency:          float = 50.0,
        replan_threshold:   int   = 15,
        chunk_blend_frames: int   = 2,
        max_action_steps:   int   = 30,
        denoising_steps:    int   = 4,
        device:             str   = "cuda",
        lang_instruction:   str   = "",
        strict:             bool  = True,
        cuda_memory_fraction: float = 0.42,
        latency_compensation: bool = True,
        enable_rerun:       bool  = False,
        rerun_memory_limit: str   = "400MB",
        dry_run:            bool  = False,
        async_inference:    bool  = False,
        direct_dds:         bool  = True,
        network_interface:  str   = "eth0",
        eef_type:           str   = "none",
        input_root_xyz:     tuple[float, float, float] = (0.0, 0.0, 0.78866148),
        sensor_timeout:      float = 0.5,
        max_publish_seconds: float = 0.0,
        root_mode:           str   = "policy",
        pelvis_ema_prev:     float = 0.88,
        torso_ema_prev:      float = 0.70,
        root_ema_prev:       float = 0.80,
        arm_ema_prev:        float = 0.78,
        leg_ema_prev:        float = 0.82,
        wrist_ema_prev:      float = 0.75,
        max_joint_step:      float = 0.04,
        max_wrist_step:      float = 0.12,
        max_root_step:       float = 0.01,
        max_root_rot_deg:    float = 3.0,
        max_hand_step:       float = 0.10,
        enable_rtc:          bool  = False,
        rtc_overlap_steps:   int   = 30,
        rtc_ramp_rate:       float = 2.0,
        rtc_max_frozen_steps: int  = 6,
        policy=None,
        backend_name:        str   = "OpenPI pi0.5",
    ):
        self.dt                   = 1.0 / frequency
        self.frequency            = float(frequency)
        self.replan_threshold     = replan_threshold
        self.chunk_blend_frames   = max(0, int(chunk_blend_frames))
        self.max_action_steps     = max(1, int(max_action_steps))
        self.latency_compensation = latency_compensation
        self.lang_instruction     = lang_instruction
        self.dry_run              = bool(dry_run)
        self.async_inference      = bool(async_inference)
        self.direct_dds           = bool(direct_dds)
        self.input_root_xyz       = np.asarray(input_root_xyz, dtype=np.float32).reshape(-1)
        if self.input_root_xyz.shape != (3,) or not np.all(np.isfinite(self.input_root_xyz)):
            raise ValueError(f"input_root_xyz must contain 3 finite values, got {input_root_xyz}")
        self.sensor_timeout       = float(sensor_timeout)
        self.max_publish_seconds  = max(0.0, float(max_publish_seconds))
        self.enable_rtc           = bool(enable_rtc)
        self.rtc_overlap_steps    = int(rtc_overlap_steps)
        self.rtc_ramp_rate        = float(rtc_ramp_rate)
        self.rtc_max_frozen_steps = max(1, int(rtc_max_frozen_steps))
        self.backend_name         = str(backend_name).strip() or "Policy"
        if self.sensor_timeout <= 0:
            raise ValueError(f"sensor_timeout must be > 0, got {sensor_timeout}")
        if self.enable_rtc:
            if not self.async_inference:
                raise ValueError(f"Native {self.backend_name} RTC requires --async-inference")
            if not (1 <= self.rtc_overlap_steps < self.max_action_steps):
                raise ValueError(
                    "rtc_overlap_steps must be in [1, max_action_steps), got "
                    f"{self.rtc_overlap_steps} for horizon {self.max_action_steps}"
                )
            if self.rtc_ramp_rate <= 0.0:
                raise ValueError("rtc_ramp_rate must be > 0")
        self._last_infer_elapsed  = 0.0
        self._adaptive_replan_margin = 3
        self.action_filter = LiveActionSafetyFilter(
            root_mode=root_mode,
            pelvis_ema_prev=pelvis_ema_prev,
            torso_ema_prev=torso_ema_prev,
            root_ema_prev=root_ema_prev,
            arm_ema_prev=arm_ema_prev,
            leg_ema_prev=leg_ema_prev,
            wrist_ema_prev=wrist_ema_prev,
            max_joint_step=max_joint_step,
            max_wrist_step=max_wrist_step,
            max_root_step=max_root_step,
            max_root_rot_deg=max_root_rot_deg,
            max_hand_step=max_hand_step,
        )
        logger.info(
            "Control config: publish_fps=%.1fHz, replan_threshold=%d, chunk_blend_frames=%d, max_action_steps=%d",
            self.frequency,
            self.replan_threshold,
            self.chunk_blend_frames,
            max_action_steps,
        )
        if self.dry_run:
            logger.info("DRY-RUN enabled: policy actions will not be sent to FSM or hand")
        if self.async_inference:
            logger.info("Inference mode: async action buffer")
        else:
            logger.info("Inference mode: sync chunk playback; every predicted action frame is sent before replanning")
        if self.enable_rtc:
            logger.info(
                "Native %s RTC enabled: horizon=%d overlap=%d execution=%d ramp=%.2f max_frozen=%d",
                self.backend_name,
                self.max_action_steps,
                self.rtc_overlap_steps,
                self.max_action_steps - self.rtc_overlap_steps,
                self.rtc_ramp_rate,
                self.rtc_max_frozen_steps,
            )

        if self.direct_dds:
            logger.info("Using direct wired DDS on %s (no new505 ZMQ bridge)", network_interface)
            from unitree_sdk2py.core.channel import ChannelFactoryInitialize

            ChannelFactoryInitialize(0, network_interface)
            self.lowstate = _DirectLowStateAdapter()
            if self.dry_run:
                # Read DDS lowstate and the image stream only. In particular, do not
                # construct LocoClient or a hand controller: some hand constructors
                # send an initial command as part of initialization.
                self.fsm_pub = _DryRunFSMSmpl()
                self.hand = _DryRunHand(eef_type)
                logger.info("Direct DDS dry-run is read-only: FSM/body/hand writers were not created")
            else:
                self.fsm_pub = _DirectFSMSmplAdapter()
                self.hand = _DirectHandAdapter(eef_type)
        else:
            raise ValueError("Only direct DDS is supported")
        self.img_stream = ImageStream(server_address, image_port)
        self.policy = policy
        if self.policy is None:
            raise ValueError("An OpenPI policy adapter is required")
        body_state_dim = self.policy.state_dims.get(self.policy.state_keys[0], 0)
        self._requires_root_pose = body_state_dim == 36
        if self._requires_root_pose and self.direct_dds:
            logger.info(
                "Checkpoint input is root7+joints29: root x/y use episode-relative "
                "rt/odommodestate and z uses live body_height"
            )
        elif self._requires_root_pose:
            logger.warning(
                "Checkpoint input is root7+joints29 but bridge mode has no odometry; "
                "live root_xyz is fixed at %s",
                self.input_root_xyz.tolist(),
            )
        else:
            logger.warning(
                "Checkpoint has no base/root pose input: keep the G1 base stationary while "
                "policy publishing is ON"
            )
        self.action_buf  = RTCActionBuffer()

        self._obs_lock     = threading.Lock()
        self._latest_obs: dict | None = None
        self._last_action  = np.zeros(ACTION_DIM, dtype=np.float64)
        self._has_last_action = False
        self._logged_waiting_first_action = False
        self._action_state_lock = threading.Lock()

        self._infer_event = threading.Event()
        self._infer_busy  = threading.Event()
        self._running     = False
        self._threads_ok  = False
        self._worker_threads: list[threading.Thread] = []
        self._fsm_active  = False
        self._publishing  = False
        self._publish_started_at: float | None = None
        self._publish_epoch = 0
        self._watchdog_tripped = False
        self._last_root_log_time = 0.0
        self._publish_ticks = 0
        self._publish_holds = 0
        self._telemetry_started_at: float | None = None
        self._telemetry_ticks = 0
        self._telemetry_last_tick: float | None = None
        self._telemetry_intervals: list[float] = []
        self._telemetry_min_queue = 0
        self._rerun_logger = None
        self._rerun_period = self.dt
        self._next_rerun_time = 0.0
        self._rerun_frame_idx = 0
        if enable_rerun:
            if PicoRerunLogger is None:
                logger.warning("Rerun disabled: failed to import PicoRerunLogger: %s", _PIN_IMPORT_ERROR)
            else:
                try:
                    self._rerun_logger = PicoRerunLogger(
                        _make_rerun_cfg(self.frequency, rerun_memory_limit)
                    )
                    logger.info("Rerun visualization enabled at control frequency %.1f Hz", self.frequency)
                    if _PIN_IMPORT_ERROR:
                        logger.warning("G1 URDF mesh may be disabled: %s", _PIN_IMPORT_ERROR)
                except Exception as exc:
                    logger.warning("Rerun disabled: %s", exc)

    # ── threads ──────────────────────────────────────────────────────────────

    def _obs_thread(self) -> None:
        while self._running:
            t0 = time.monotonic()
            try:
                head, wrist = self.img_stream.get_images()
                body_state  = self.lowstate.body_state()
                joints      = body_state["joint_pos"]
                hand        = self.hand.get_hand_state()
                obs = build_observation(
                    head,
                    wrist,
                    joints,
                    hand,
                    self.lang_instruction,
                    root_xyz=body_state.get("root_xyz", self.input_root_xyz),
                    imu_quat=body_state.get("imu_quat"),
                )
                with self._obs_lock:
                    self._latest_obs = obs
                now = time.monotonic()
                if self._requires_root_pose and now - self._last_root_log_time >= 2.0:
                    self._last_root_log_time = now
                    root_age_fn = getattr(self.lowstate, "root_age", None)
                    root_age_ms = (
                        float(root_age_fn()) * 1000.0 if callable(root_age_fn) else float("nan")
                    )
                    logger.info(
                        "[RootObs] xyz=%s imu_quat=%s odom_age=%.0fms",
                        np.array2string(np.asarray(obs["xyz"]), precision=3),
                        np.array2string(np.asarray(obs["imu"]), precision=3),
                        root_age_ms,
                    )
            except Exception as e:
                logger.debug("[Obs] %s", e)
            time.sleep(max(0.0, self.dt - (time.monotonic() - t0)))

    def _infer_thread(self) -> None:
        while self._running:
            if not self._infer_event.wait(timeout=1.0):
                continue
            # Close the Event clear/busy-set scheduling window before the
            # control thread can enqueue a duplicate inference request.
            self._infer_busy.set()
            self._infer_event.clear()
            with self._action_state_lock:
                infer_epoch = self._publish_epoch
                publishing = self._publishing
            if not publishing:
                self._infer_busy.clear()
                continue
            with self._obs_lock:
                obs = self._latest_obs
            if obs is None:
                self._infer_busy.clear()
                continue
            t0 = time.monotonic()
            try:
                frozen_steps = int(np.ceil(self._last_infer_elapsed / self.dt))
                frozen_steps = min(
                    max(1, frozen_steps),
                    self.rtc_max_frozen_steps,
                    self.rtc_overlap_steps,
                )
                chunk = self.policy.predict_chunk(
                    obs,
                    enable_rtc=self.enable_rtc,
                    rtc_overlap_steps=self.rtc_overlap_steps,
                    rtc_frozen_steps=frozen_steps,
                    rtc_ramp_rate=self.rtc_ramp_rate,
                )   # (n, 94), consumed at --freq
                elapsed = time.monotonic() - t0
                self._last_infer_elapsed = elapsed
                src_len = len(chunk)
                skip = 0
                with self._action_state_lock:
                    has_published_action = self._has_last_action
                # On the first inference the robot has executed no policy frame,
                # so skipping by model latency jumps directly into the future.
                # Latency compensation only makes sense once playback is running.
                if self.latency_compensation and has_published_action:
                    skip = min(int(round(elapsed / self.dt)), max(0, len(chunk) - 1))
                    chunk = chunk[skip:]
                with self._action_state_lock:
                    install = self._publishing and self._publish_epoch == infer_epoch
                    if install:
                        n_blend, raw_gap, blended_gap = self.action_buf.replace_crossfade(
                            chunk, self.chunk_blend_frames
                        )
                if not install:
                    logger.info(
                        "[Infer] discarded stale chunk (session %d is no longer active)",
                        infer_epoch,
                    )
                if not getattr(self.policy, "supports_native_rtc", True):
                    rtc_status = "n/a"
                elif self.enable_rtc:
                    rtc_status = "native" if self.policy.last_rtc_used else "bootstrap"
                else:
                    rtc_status = "off"
                logger.info(
                    "[Infer] rtc=%s frozen=%d src=%d -> q=%d@%.1fHz skip=%d "
                    "splice=%d gap=%.4f->%.4f replan<=%d %.0fms",
                    rtc_status,
                    frozen_steps,
                    src_len,
                    len(chunk),
                    self.frequency,
                    skip,
                    n_blend if install else 0,
                    raw_gap if install else 0.0,
                    blended_gap if install else 0.0,
                    self._effective_replan_threshold(),
                    elapsed * 1000,
                )
            except Exception as e:
                logger.error("[Infer] %s", e)
            finally:
                self._infer_busy.clear()

    def _blend_chunk_from_last_action(self, chunk: np.ndarray) -> np.ndarray:
        """Smoothly transition from the last published action into a newly inferred chunk."""
        if self.chunk_blend_frames <= 0 or len(chunk) == 0:
            return chunk
        with self._action_state_lock:
            if not self._has_last_action:
                return chunk
            from_action = self._last_action.copy()

        blended = np.asarray(chunk, dtype=np.float64).copy()
        n = min(self.chunk_blend_frames, len(blended))
        for i in range(n):
            alpha = float(i + 1) / float(n)
            blended[i] = blend_action94(from_action, blended[i], alpha)
        logger.debug("[Infer] blended first %d frames from last published action", n)
        return blended

    def _reset_last_action_state(self) -> None:
        with self._action_state_lock:
            self._has_last_action = False
            self._logged_waiting_first_action = False

    def _set_publishing(self, enabled: bool) -> int:
        """Change publish state and invalidate every older in-flight inference."""
        with self._action_state_lock:
            self._publishing = bool(enabled)
            self._publish_epoch += 1
            epoch = self._publish_epoch
        if enabled:
            self._publish_ticks = 0
            self._publish_holds = 0
            # Start rate measurement on the first emitted action, not while a
            # cold first inference is still running.
            self._telemetry_started_at = None
            self._telemetry_ticks = 0
            self._telemetry_last_tick = None
            self._telemetry_intervals = []
            self._telemetry_min_queue = self.max_action_steps
        return epoch

    def _start_workers(self) -> None:
        if self._threads_ok:
            return
        self._running = True
        obs_thread = threading.Thread(target=self._obs_thread, daemon=True, name="Obs")
        obs_thread.start()
        self._worker_threads.append(obs_thread)
        if self.async_inference:
            infer_thread = threading.Thread(target=self._infer_thread, daemon=True, name="Infer")
            infer_thread.start()
            self._worker_threads.append(infer_thread)
        self._threads_ok = True

    def _stop_workers(self) -> None:
        self._running = False
        self._set_publishing(False)
        self._publish_started_at = None
        self._infer_event.set()
        for worker in self._worker_threads:
            worker.join(timeout=5.0)
            if worker.is_alive():
                logger.warning("Worker thread did not stop cleanly: %s", worker.name)

    # ── init helpers ─────────────────────────────────────────────────────────

    def _wait_sensors(self) -> None:
        logger.info("Waiting for LowState...")
        if not self.lowstate.wait_for_data(5.0):
            raise RuntimeError("LowState timeout")
        if self.direct_dds and self._requires_root_pose:
            logger.info("Waiting for rt/odommodestate...")
            wait_for_root = getattr(self.lowstate, "wait_for_root", None)
            if not callable(wait_for_root) or not wait_for_root(5.0):
                raise RuntimeError(
                    "rt/odommodestate timeout: 48D checkpoint requires live root displacement"
                )
        logger.info("Waiting for images...")
        if not self.img_stream.wait_for_data(10.0):
            raise RuntimeError("Image stream timeout")
        logger.info("Sensors OK")

    def _enter_fsm505(self) -> None:
        reset_imu_reference = getattr(self.lowstate, "reset_imu_reference", None)
        if callable(reset_imu_reference):
            reset_imu_reference()
        self.action_filter.reset(self.hand.get_hand_state())
        if not self.fsm_pub.switch_fsm(505):
            raise RuntimeError("Cannot switch to FSM 505")
        if not self.hand.switch_fsm(505):
            logger.warning("Hand FSM 505 command failed through bridge")
        # Do NOT publish a zero 82D frame — zeros would drive the robot to origin.
        # FSM 505 holds its own pose internally until the first pico_smpl arrives.
        logger.info("FSM 505 active.  Press 'k' to start inference.")

    # ── control tick ─────────────────────────────────────────────────────────

    def _publish_action_frame(self, action: np.ndarray) -> None:
        if self._publish_started_at is None:
            self._publish_started_at = time.monotonic()
        action = np.asarray(action, dtype=np.float64).copy()
        prepare_hand = getattr(self.hand, "prepare_cmd", None)
        if callable(prepare_hand):
            action[SMPL_FRAME_DIM:SMPL_FRAME_DIM + HAND_DIM] = prepare_hand(
                action[SMPL_FRAME_DIM:SMPL_FRAME_DIM + HAND_DIM]
            )
        action = self.action_filter(action)
        with self._action_state_lock:
            self._last_action = action.copy()
            self._has_last_action = True
            self._logged_waiting_first_action = False

        smpl_frame = action[:SMPL_FRAME_DIM].copy()
        smpl_frame[72:76] = normalize_quat_wxyz(smpl_frame[72:76])
        if not self.dry_run:
            self.fsm_pub.publish_smpl(smpl_frame)

        if not self.dry_run:
            self.hand.send_cmd(action[SMPL_FRAME_DIM:SMPL_FRAME_DIM + HAND_DIM])

        rerun_action = action.copy()
        rerun_action[:SMPL_FRAME_DIM] = smpl_frame
        self._maybe_log_rerun(rerun_action)
        self._publish_ticks += 1
        self._telemetry_ticks += 1
        now = time.monotonic()
        if self._telemetry_started_at is None:
            self._telemetry_started_at = now
            self._telemetry_last_tick = now
            self._telemetry_min_queue = self.action_buf.size()
            return
        if self._telemetry_last_tick is not None:
            self._telemetry_intervals.append(now - self._telemetry_last_tick)
        self._telemetry_last_tick = now
        self._telemetry_min_queue = min(self._telemetry_min_queue, self.action_buf.size())
        telemetry_elapsed = now - self._telemetry_started_at
        if telemetry_elapsed >= 2.0:
            intervals = np.asarray(self._telemetry_intervals, dtype=np.float64)
            tick_p95_ms = float(np.percentile(intervals, 95) * 1000.0) if intervals.size else 0.0
            tick_max_ms = float(np.max(intervals) * 1000.0) if intervals.size else 0.0
            missed = int(np.count_nonzero(intervals > 1.5 * self.dt))
            hold_ratio = self._publish_holds / max(1, self._telemetry_ticks)
            logger.info(
                "[Ctrl] publish=%.1fHz tick_p95=%.1fms max=%.1fms missed=%d "
                "queue=%d(min=%d) infer=%.0fms holds=%d(%.1f%%) total_ticks=%d",
                self._telemetry_ticks / telemetry_elapsed,
                tick_p95_ms,
                tick_max_ms,
                missed,
                self.action_buf.size(),
                self._telemetry_min_queue,
                self._last_infer_elapsed * 1000.0,
                self._publish_holds,
                hold_ratio * 100.0,
                self._publish_ticks,
            )
            self._telemetry_started_at = now
            self._telemetry_ticks = 0
            self._publish_holds = 0
            self._telemetry_intervals = []
            self._telemetry_min_queue = self.action_buf.size()

    def _sensors_fresh(self) -> bool:
        if not self.direct_dds:
            return True
        lowstate_age = self.lowstate.age()
        image_age = self.img_stream.age()
        root_age_fn = getattr(self.lowstate, "root_age", None)
        root_age = (
            float(root_age_fn())
            if self._requires_root_pose and callable(root_age_fn)
            else 0.0
        )
        if (
            lowstate_age <= self.sensor_timeout
            and image_age <= self.sensor_timeout
            and root_age <= self.sensor_timeout
        ):
            return True
        if not self._watchdog_tripped:
            self._watchdog_tripped = True
            logger.critical(
                "[WATCHDOG] stale live input: lowstate_age=%.3fs image_age=%.3fs "
                "odom_age=%.3fs limit=%.3fs; stopping publish",
                lowstate_age,
                image_age,
                root_age,
                self.sensor_timeout,
            )
        self._set_publishing(False)
        self._publish_started_at = None
        self._infer_event.clear()
        self.action_buf.replace([])
        self._reset_last_action_state()
        return False

    def _publish_time_available(self) -> bool:
        if self.max_publish_seconds <= 0 or self._publish_started_at is None:
            return True
        elapsed = time.monotonic() - self._publish_started_at
        if elapsed < self.max_publish_seconds:
            return True
        self._set_publishing(False)
        self._publish_started_at = None
        self._infer_event.clear()
        self.action_buf.replace([])
        self._reset_last_action_state()
        logger.warning(
            ">>> PUBLISH AUTO-OFF after %.2fs safety limit; press 'p' to return to FSM 801 <<<",
            self.max_publish_seconds,
        )
        return False

    def _run_sync_policy_chunk(self) -> None:
        with self._obs_lock:
            obs = self._latest_obs
        if obs is None:
            if not self._logged_waiting_first_action:
                logger.info("[Sync] waiting for first observation before inference.")
                self._logged_waiting_first_action = True
            time.sleep(self.dt)
            return

        t0 = time.monotonic()
        try:
            chunk = self.policy.predict_chunk(obs)
        except Exception as exc:
            logger.error("[SyncInfer] %s", exc)
            time.sleep(self.dt)
            return

        elapsed = time.monotonic() - t0
        self._last_infer_elapsed = elapsed
        logger.info(
            "[SyncInfer] predicted %d frames in %.0fms; sending all at %.1fHz",
            len(chunk),
            elapsed * 1000,
            self.frequency,
        )

        for action in chunk:
            if not self._publishing or not self._running:
                break
            frame_t0 = time.monotonic()
            self._publish_action_frame(action)
            sleep_t = self.dt - (time.monotonic() - frame_t0)
            if sleep_t > 0:
                time.sleep(sleep_t)

    def _control_tick(self) -> None:
        # Before inference starts (_publishing=False), send nothing at all.
        # FSM 505 holds the robot's own pose internally.
        if not self._publishing:
            return
        if not self._publish_time_available():
            return
        if not self._sensors_fresh():
            return

        action = self.action_buf.pop()
        if action is None:
            with self._action_state_lock:
                if not self._has_last_action:
                    if not self._logged_waiting_first_action:
                        logger.info("[CtrlTick] waiting for first inferred action; requesting inference.")
                        self._logged_waiting_first_action = True
                    if not self._infer_busy.is_set() and not self._infer_event.is_set():
                        self._infer_event.set()
                    return
                # Buffer empty mid-inference: hold last published frame
                action = self._last_action.copy()
                self._publish_holds += 1
        else:
            action = np.asarray(action, dtype=np.float64)

        if self.action_buf.size() <= self._effective_replan_threshold():
            if not self._infer_busy.is_set() and not self._infer_event.is_set():
                self._infer_event.set()

        self._publish_action_frame(action)

    def _effective_replan_threshold(self) -> int:
        if self.enable_rtc:
            # Native RTC takes the last `overlap` frames of the previous
            # horizon as its inpainting prefix.  Trigger at that exact plan
            # index; an adaptive threshold would time-shift the prefix.
            return self.rtc_overlap_steps
        infer_frames = int(np.ceil(self._last_infer_elapsed / self.dt)) if self._last_infer_elapsed > 0 else 0
        adaptive = infer_frames + self.chunk_blend_frames + self._adaptive_replan_margin
        return min(max(int(self.replan_threshold), adaptive), max(0, self.max_action_steps - 1))

    def _maybe_log_rerun(self, action: np.ndarray) -> None:
        if self._rerun_logger is None:
            return
        now = time.monotonic()
        if now < self._next_rerun_time:
            return

        with self._obs_lock:
            obs = self._latest_obs
        if obs is None:
            images = {"head": None, "wrist": None}
        else:
            images = {
                "head": obs.get("video", {}).get("head"),
                "wrist": obs.get("video", {}).get("wrist"),
            }

        self._rerun_logger.log_step(
            frame_idx=self._rerun_frame_idx,
            images=images,
            pose_82d=np.asarray(action[:SMPL_FRAME_DIM], dtype=np.float64),
            gmr_qpos=None,
            buttons={},
            g1_body_state=self.lowstate.body_state(),
        )
        self._rerun_frame_idx += 1
        self._next_rerun_time += self._rerun_period
        if self._next_rerun_time < now:
            self._next_rerun_time = now + self._rerun_period

    # ── main loop ────────────────────────────────────────────────────────────

    def run(self) -> None:
        self._wait_sensors()

        print("\n" + "=" * 58)
        print(f"  {self.backend_name} SMPL 94D — FSM 505")
        if self.dry_run:
            print("  DRY-RUN: k = inference preview on/off    q = quit")
        else:
            print("  p = FSM505/801    k = publish on/off    q = quit")
        print("=" * 58 + "\n")

        old = termios.tcgetattr(sys.stdin) if sys.stdin.isatty() else None
        if old:
            tty.setcbreak(sys.stdin.fileno())
        try:
            self._loop()
        except KeyboardInterrupt:
            logger.info("Interrupted; stopping publish and returning to FSM 801.")
        finally:
            if old:
                termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old)
            self._stop_workers()
            if not self.dry_run:
                self.fsm_pub.stop()
                self.hand.switch_fsm(801)
            self.lowstate.shutdown()
            self.fsm_pub.shutdown()
            self.hand.shutdown()
            self.img_stream.shutdown()
            if self._rerun_logger is not None:
                try:
                    import rerun as rr

                    rr.disconnect()
                except Exception as exc:
                    logger.debug("Rerun disconnect failed: %s", exc)

    def _loop(self) -> None:
        next_tick = time.monotonic()
        _last_key_time: dict[str, float] = {}
        _KEY_DEBOUNCE = 0.5  # seconds — ignore repeated key within this window

        def _key_ok(k: str) -> bool:
            now = time.monotonic()
            if now - _last_key_time.get(k, 0.0) < _KEY_DEBOUNCE:
                return False
            _last_key_time[k] = now
            return True

        while True:
            key = _getch_nonblock() if sys.stdin.isatty() else None

            if key == "q" and _key_ok("q"):
                logger.info("Quit.")
                break

            elif key == "p" and _key_ok("p"):
                if self.dry_run:
                    logger.info("Dry-run mode: 'p' is disabled; press 'k' to run inert inference.")
                    continue
                if not self._fsm_active:
                    logger.info("Entering FSM 505...")
                    self.action_buf.replace([])
                    self._reset_last_action_state()
                    self._enter_fsm505()
                    self._fsm_active = True
                    next_tick = time.monotonic()
                    logger.info(">>> FSM 505 <<<")
                else:
                    logger.info("Leaving FSM 505...")
                    self._set_publishing(False)
                    self._publish_started_at = None
                    self._fsm_active = False
                    self.action_buf.replace([])
                    self._reset_last_action_state()
                    self.fsm_pub.stop()
                    self.hand.switch_fsm(801)
                    logger.info(">>> FSM 801 <<<")

            elif key == "k":
                if self.dry_run:
                    if not self._publishing:
                        self._start_workers()
                        self.policy.reset()
                        self.action_buf.replace([])
                        self._reset_last_action_state()
                        self.action_filter.reset(self.hand.get_hand_state())
                        self._set_publishing(True)
                        self._publish_started_at = None
                        self._watchdog_tripped = False
                        if self.async_inference:
                            self._infer_event.set()
                        next_tick = time.monotonic()
                        logger.info(">>> DRY-RUN PREVIEW ON <<<")
                    else:
                        self._set_publishing(False)
                        self._publish_started_at = None
                        self._infer_event.clear()
                        self.action_buf.replace([])
                        self._reset_last_action_state()
                        logger.info(">>> DRY-RUN PREVIEW OFF <<<")
                elif not self._fsm_active:
                    logger.warning("Press 'p' first to enter FSM 505.")
                elif not self._publishing:
                    self._start_workers()
                    self.policy.reset()
                    self.action_buf.replace([])
                    self._reset_last_action_state()
                    self._set_publishing(True)
                    self._publish_started_at = None
                    self._watchdog_tripped = False
                    if self.async_inference:
                        self._infer_event.set()
                    logger.info(">>> PUBLISH ON <<<")
                else:
                    self._set_publishing(False)
                    self._publish_started_at = None
                    self._infer_event.clear()
                    self.action_buf.replace([])
                    self._reset_last_action_state()
                    logger.info(">>> PUBLISH OFF <<<")

            if self._fsm_active or self.dry_run:
                if self._publishing and not self.async_inference:
                    self._run_sync_policy_chunk()
                    next_tick = time.monotonic()
                else:
                    self._control_tick()
                    next_tick += self.dt
                    sleep_t = next_tick - time.monotonic()
                    if sleep_t > 0:
                        time.sleep(sleep_t)
                    else:
                        next_tick = time.monotonic()
            else:
                time.sleep(0.05)
