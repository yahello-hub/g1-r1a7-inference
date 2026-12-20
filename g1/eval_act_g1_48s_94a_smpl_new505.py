#!/usr/bin/env python3
"""Safe 48D-state adapter for the existing ACT/FSM-505 deployment script.

Reuses the action interpolation, blending and FSM-505 publisher in act_base.

Checkpoint observation contract:
    observation.images.cam_left_high: float32 RGB CHW (3, 480, 2560)
        [head_left | head_right | wrist_left | wrist_right]
    observation.state: float32 (48,)
        root_xyz(3) + relative_imu_quat_wxyz(4) + G1_joints(29) + hand(12)
    action: float32 (94,)
        pico_smpl(82) + hand(12)

Safety defaults:
    * dry-run is the default; pass --live to enable robot commands.
    * live mode with the fixed root-position approximation additionally
      requires --accept-fixed-root.
    * stale observations, stale chunks, invalid values, or an empty action
      buffer stop publishing instead of holding an old action forever.
"""

from __future__ import annotations

import argparse
import json
import logging
import select
import sys
import termios
import threading
import time
import tty
from pathlib import Path

import cv2
import numpy as np

from view_robot_camera import CameraViewerProcess

import act_base as base


IMAGE_KEY = "observation.images.cam_left_high"
STATE_KEY = "observation.state"
ACTION_KEY = "action"
IMAGE_SHAPE = (3, 480, 2560)
STATE_DIM = 48
ROBOT_STATE_DIM = 36
JOINT_DIM = 29
HAND_DIM = 12
ACTION_DIM = 94
SMPL_DIM = 82


logger = logging.getLogger("act_g1_48s_94a")


class LocalACTPolicy48:
    """Load this ACT checkpoint on the requested device with matching processors."""

    def __init__(self, checkpoint_path: str, device: str = "cuda", max_action_steps: int = 30):
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.act.modeling_act import ACTPolicy
        from lerobot.processor.pipeline import DataProcessorPipeline

        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(
                f"--device {device!r} was requested, but PyTorch cannot access a CUDA GPU. "
                "Use --device cpu only for validation; real-time deployment requires a GPU."
            )

        pretrained_dir = Path(checkpoint_path) / "pretrained_model"
        logger.info("Loading ACT policy from %s on %s", pretrained_dir, device)
        config = PreTrainedConfig.from_pretrained(
            pretrained_dir,
            cli_overrides=[f"--device={device}"],
        )
        self.policy = ACTPolicy.from_pretrained(pretrained_dir, config=config)
        self.policy.eval()
        self.device = device
        self.max_action_steps = max(1, int(max_action_steps))

        pre_path = pretrained_dir / "policy_preprocessor.json"
        post_path = pretrained_dir / "policy_postprocessor.json"
        self.preprocessor = (
            DataProcessorPipeline.from_pretrained(
                pretrained_dir,
                config_filename=pre_path.name,
                overrides={"device_processor": {"device": device}},
            )
            if pre_path.exists()
            else None
        )
        self.postprocessor = (
            DataProcessorPipeline.from_pretrained(
                pretrained_dir,
                config_filename=post_path.name,
            )
            if post_path.exists()
            else None
        )
        if self.postprocessor is None:
            raise RuntimeError(
                f"Missing {post_path}; refusing to publish normalized actions to the robot."
            )
        self._logged_action_stats = False
        logger.info(
            "ACT loaded: chunk=%d deploy=%d action=%dD preprocessor=%s postprocessor=ON",
            self.policy.config.chunk_size,
            min(self.max_action_steps, self.policy.config.n_action_steps),
            ACTION_DIM,
            "ON" if self.preprocessor is not None else "OFF",
        )

    def reset(self) -> None:
        self.policy.reset()

    def predict_chunk(self, observation: dict) -> np.ndarray:
        import torch

        if self.preprocessor is not None:
            observation = self.preprocessor(observation)

        batch = {}
        for key, value in observation.items():
            if isinstance(value, np.ndarray):
                value = torch.from_numpy(value)
            if isinstance(value, torch.Tensor):
                value = value.float().to(self.device)
                if key.startswith("observation.images") and value.ndim == 3:
                    value = value.unsqueeze(0)
                elif value.ndim == 1:
                    value = value.unsqueeze(0)
            batch[key] = value

        with torch.inference_mode():
            actions = self.policy.predict_action_chunk(batch).squeeze(0)
            actions = self.postprocessor({"action": actions})["action"]

        deploy_steps = min(self.max_action_steps, self.policy.config.n_action_steps)
        actions = actions[:deploy_steps]
        if actions.ndim != 2 or actions.shape[1] != ACTION_DIM:
            raise RuntimeError(
                f"Policy returned {tuple(actions.shape)}; expected (steps, {ACTION_DIM})"
            )

        result = actions.detach().cpu().numpy().astype(np.float32, copy=False)
        if not self._logged_action_stats:
            first = result[0]
            logger.info(
                "[ActionStats] body82=[%.3f, %.3f] quat_norm=%.3f hand12=[%.3f, %.3f]",
                float(first[:SMPL_DIM].min()),
                float(first[:SMPL_DIM].max()),
                float(np.linalg.norm(first[72:76])),
                float(first[SMPL_DIM:].min()),
                float(first[SMPL_DIM:].max()),
            )
            self._logged_action_stats = True
        return result


def normalize_quat_wxyz(quat: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(quat))
    if not np.isfinite(norm) or norm < 1e-8:
        raise ValueError(f"Invalid quaternion norm: {norm}")
    return quat / norm


def quat_conjugate_wxyz(quat: np.ndarray) -> np.ndarray:
    w, x, y, z = normalize_quat_wxyz(quat)
    return np.array([w, -x, -y, -z], dtype=np.float64)


def quat_multiply_wxyz(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = np.asarray(left, dtype=np.float64)
    w2, x2, y2, z2 = np.asarray(right, dtype=np.float64)
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def relative_quat_wxyz(reference: np.ndarray, current: np.ndarray) -> np.ndarray:
    """Match recording: relative_rot = first_rot.inv() * current_rot."""
    result = quat_multiply_wxyz(quat_conjugate_wxyz(reference), current)
    result = normalize_quat_wxyz(result)
    # The training episode uses the identity quaternion at its first frame and
    # its recorded w component stays positive. q and -q are equivalent, but
    # choosing a stable hemisphere avoids a discontinuity in model inputs.
    if result[0] < 0.0:
        result = -result
    return result


class SpliceActionBuffer(base.RTCActionBuffer):
    """Atomically splice a new ACT chunk into the unplayed part of the old plan."""

    def replace_spliced(
        self,
        chunk: np.ndarray,
        overlap_steps: int,
        old_weight: float,
        validator,
    ) -> tuple[np.ndarray, int, float, float]:
        new_chunk = np.asarray(chunk, dtype=np.float64).copy()
        with self._lock:
            old_chunk = np.asarray(list(self._queue), dtype=np.float64)
            overlap = min(
                max(0, int(overlap_steps)),
                len(old_chunk),
                len(new_chunk),
            )
            raw_delta = 0.0
            spliced_delta = 0.0
            if overlap > 0:
                raw_delta = float(np.mean(np.abs(new_chunk[0] - old_chunk[0])))
                for index in range(overlap):
                    # Trust the already-playing plan most at the boundary, then
                    # smoothly hand authority to the fresh prediction.
                    progress = index / max(1, overlap - 1)
                    weight_old = float(old_weight) * (1.0 - progress)
                    new_chunk[index] = base.blend_action94(
                        old_chunk[index],
                        new_chunk[index],
                        1.0 - weight_old,
                    )
                spliced_delta = float(np.mean(np.abs(new_chunk[0] - old_chunk[0])))

            new_chunk = validator(new_chunk)
            self._queue.clear()
            self._queue.extend(new_chunk)
        return new_chunk, overlap, raw_delta, spliced_delta


def verify_checkpoint_contract(checkpoint: str | Path) -> Path:
    resolved = Path(base.resolve_checkpoint_path(str(checkpoint)))
    config_path = resolved / "pretrained_model" / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))

    input_features = config.get("input_features", {})
    output_features = config.get("output_features", {})
    visual_keys = [
        key for key, value in input_features.items()
        if str(value.get("type", "")).upper() == "VISUAL"
    ]

    errors: list[str] = []
    if visual_keys != [IMAGE_KEY]:
        errors.append(f"visual keys={visual_keys}, expected only [{IMAGE_KEY!r}]")
    image_shape = tuple(input_features.get(IMAGE_KEY, {}).get("shape", []))
    if image_shape != IMAGE_SHAPE:
        errors.append(f"image shape={image_shape}, expected {IMAGE_SHAPE}")
    state_shape = tuple(input_features.get(STATE_KEY, {}).get("shape", []))
    if state_shape != (STATE_DIM,):
        errors.append(f"state shape={state_shape}, expected {(STATE_DIM,)}")
    action_shape = tuple(output_features.get(ACTION_KEY, {}).get("shape", []))
    if action_shape != (ACTION_DIM,):
        errors.append(f"action shape={action_shape}, expected {(ACTION_DIM,)}")
    if errors:
        raise RuntimeError("Checkpoint contract mismatch:\n  - " + "\n  - ".join(errors))

    logger.info(
        "Checkpoint contract OK: image=%s state=%s action=%s",
        image_shape,
        state_shape,
        action_shape,
    )
    return resolved


class LiveStateReader48:
    """Read LowState and expose the checkpoint's 36D robot-state prefix.

    LowState supplies the IMU quaternion and 29 motor positions, but no reliable
    root translation. root_xyz is therefore explicit and fixed. The default z
    is the training-dataset median; live execution requires an acknowledgement
    flag so this approximation cannot be enabled accidentally.
    """

    def __init__(self, root_xyz: np.ndarray):
        from unitree_sdk2py.core.channel import ChannelSubscriber
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_ as LowStateHG

        root_xyz = np.asarray(root_xyz, dtype=np.float64).reshape(-1)
        if root_xyz.shape != (3,) or not np.isfinite(root_xyz).all():
            raise ValueError(f"root_xyz must contain 3 finite values, got {root_xyz}")

        self._root_xyz = root_xyz.copy()
        self._joint_pos = np.zeros(JOINT_DIM, dtype=np.float64)
        self._raw_imu_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self._reference_imu_quat = self._raw_imu_quat.copy()
        self._relative_imu_quat = self._raw_imu_quat.copy()
        self._last_update = 0.0
        self._lock = threading.Lock()
        self._received = threading.Event()

        self._subscriber = ChannelSubscriber("rt/lowstate", LowStateHG)
        self._subscriber.Init(self._callback, 10)

    def _callback(self, msg) -> None:
        try:
            motor_state = list(msg.motor_state)
            if len(motor_state) < JOINT_DIM:
                return
            joints = np.asarray(
                [motor_state[index].q for index in range(JOINT_DIM)],
                dtype=np.float64,
            )
            raw_quat = normalize_quat_wxyz(np.asarray(msg.imu_state.quaternion))
            if not np.isfinite(joints).all():
                return
        except Exception as exc:
            logger.warning("[LowState] rejected malformed message: %s", exc)
            return

        with self._lock:
            self._joint_pos[:] = joints
            self._raw_imu_quat[:] = raw_quat
            self._relative_imu_quat[:] = relative_quat_wxyz(
                self._reference_imu_quat,
                raw_quat,
            )
            self._last_update = time.monotonic()
        self._received.set()

    def reset_reference(self) -> None:
        """Reset IMU orientation to identity, matching a new training episode."""
        with self._lock:
            self._reference_imu_quat[:] = self._raw_imu_quat
            self._relative_imu_quat[:] = np.array(
                [1.0, 0.0, 0.0, 0.0],
                dtype=np.float64,
            )
        logger.info("LowState IMU reference reset; input quaternion starts at identity")

    def wait_for_data(self, timeout: float = 5.0) -> bool:
        return self._received.wait(timeout=timeout)

    @property
    def joint_pos(self) -> np.ndarray:
        """Compatibility property used by the original observation thread."""
        with self._lock:
            return np.concatenate(
                [self._root_xyz, self._relative_imu_quat, self._joint_pos]
            ).astype(np.float32)

    @property
    def age_s(self) -> float:
        with self._lock:
            updated = self._last_update
        return float("inf") if updated <= 0.0 else time.monotonic() - updated


class TimestampedImageStream:
    """Receive and preserve one 480x2560 four-view composite JPEG."""

    HEAD_SHAPE = (480, 1280, 3)
    WRIST_SHAPE = (480, 1280, 3)

    def __init__(self, server_address: str = "192.168.123.164", port: int = 5555):
        import zmq

        self._head = np.zeros(self.HEAD_SHAPE, dtype=np.uint8)
        self._wrist = np.zeros(self.WRIST_SHAPE, dtype=np.uint8)
        self._last_update = 0.0
        self._last_bad_shape_log = 0.0
        self._lock = threading.Lock()
        self._ready = threading.Event()
        self._stop = threading.Event()

        self._context = zmq.Context()
        self._sock = self._context.socket(zmq.SUB)
        self._sock.connect(f"tcp://{server_address}:{port}")
        self._sock.setsockopt(zmq.SUBSCRIBE, b"")
        self._sock.setsockopt(zmq.RCVHWM, 2)
        self._sock.setsockopt(zmq.LINGER, 0)
        self._sock.setsockopt(zmq.RCVTIMEO, 200)
        self._thread = threading.Thread(
            target=self._loop,
            daemon=True,
            name="ImgStream48",
        )
        self._thread.start()
        logger.info("ImageStream48 -> tcp://%s:%d", server_address, port)

    def _loop(self) -> None:
        import zmq

        while not self._stop.is_set():
            try:
                raw = self._sock.recv()
            except zmq.Again:
                continue
            except Exception as exc:
                if not self._stop.is_set():
                    logger.warning("[Image] receive failed: %s", exc)
                continue

            image = cv2.imdecode(
                np.frombuffer(raw, dtype=np.uint8),
                cv2.IMREAD_COLOR,
            )
            if image is None:
                continue

            height, width = image.shape[:2]
            if (height, width) == (480, 2560):
                head = image[:, :1280]
                wrist = image[:, 1280:]
            elif (height, width) == (960, 1280):
                # Compatibility with the alternative vertical transport layout.
                head = image[:480, :]
                wrist = image[480:, :]
            else:
                now = time.monotonic()
                if now - self._last_bad_shape_log > 2.0:
                    logger.error(
                        "[Image] rejected shape=%s; expected 480x2560 or 960x1280",
                        image.shape,
                    )
                    self._last_bad_shape_log = now
                continue

            with self._lock:
                self._head[:] = head
                self._wrist[:] = wrist
                self._last_update = time.monotonic()
            self._ready.set()

    def wait_for_data(self, timeout: float = 10.0) -> bool:
        return self._ready.wait(timeout=timeout)

    def get_images(self) -> tuple[np.ndarray, np.ndarray]:
        with self._lock:
            return self._head.copy(), self._wrist.copy()

    @property
    def age_s(self) -> float:
        with self._lock:
            updated = self._last_update
        return float("inf") if updated <= 0.0 else time.monotonic() - updated

    def shutdown(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)
        try:
            self._sock.close(linger=0)
        finally:
            self._context.term()


def build_observation48(
    head_img: np.ndarray,
    wrist_img: np.ndarray,
    robot_state36: np.ndarray,
    hand_state: np.ndarray,
) -> dict[str, np.ndarray]:
    head_img = np.asarray(head_img)
    wrist_img = np.asarray(wrist_img)
    if head_img.shape != (480, 1280, 3):
        raise ValueError(f"head image shape={head_img.shape}, expected (480, 1280, 3)")
    if wrist_img.shape != (480, 1280, 3):
        raise ValueError(f"wrist image shape={wrist_img.shape}, expected (480, 1280, 3)")

    # Preserve the training order exactly:
    # [head_left | head_right | wrist_left | wrist_right].
    composite_bgr = np.concatenate([head_img, wrist_img], axis=1)
    image_chw = base.bgr_to_chw_float32(composite_bgr)

    robot_state36 = np.asarray(robot_state36, dtype=np.float32).reshape(-1)
    hand_state = np.asarray(hand_state, dtype=np.float32).reshape(-1)
    if robot_state36.shape != (ROBOT_STATE_DIM,):
        raise ValueError(
            f"robot state prefix shape={robot_state36.shape}, expected {(ROBOT_STATE_DIM,)}"
        )
    if hand_state.shape != (HAND_DIM,):
        raise ValueError(f"hand state shape={hand_state.shape}, expected {(HAND_DIM,)}")
    state48 = np.concatenate([robot_state36, hand_state]).astype(np.float32)

    if image_chw.shape != IMAGE_SHAPE:
        raise ValueError(f"model image shape={image_chw.shape}, expected {IMAGE_SHAPE}")
    if state48.shape != (STATE_DIM,):
        raise ValueError(f"model state shape={state48.shape}, expected {(STATE_DIM,)}")
    if not np.isfinite(image_chw).all() or not np.isfinite(state48).all():
        raise ValueError("observation contains NaN or Inf")

    return {
        IMAGE_KEY: image_chw,
        STATE_KEY: state48,
    }


class DryRunPublisher:
    """FSM/body publisher with no DDS command side effects."""

    def __init__(self):
        self._frame_count = 0
        logger.warning("DRY-RUN: FSM switching and body DDS publishing are disabled")

    def switch_fsm(self, fsm_id: int) -> bool:
        logger.info("[DRY-RUN] would switch FSM -> %d", fsm_id)
        return True

    def publish_smpl(self, smpl_82d: np.ndarray) -> None:
        frame = np.asarray(smpl_82d).reshape(-1)
        if frame.shape != (SMPL_DIM,):
            raise ValueError(f"dry-run body frame shape={frame.shape}")
        self._frame_count += 1

    def stop(self) -> None:
        logger.info("[DRY-RUN] publisher stopped; no FSM command was sent")


class NullHandController:
    """No-I/O hand adapter used in dry-run mode."""

    def __init__(self, _eef_type: str = "none"):
        logger.warning("DRY-RUN: hand I/O disabled; hand observation is 12 zeros")

    def send_cmd(self, _hand_cmd: np.ndarray) -> None:
        return

    def get_hand_state(self) -> np.ndarray:
        return np.zeros(HAND_DIM, dtype=np.float64)


class SafeEvalSystem48(base.EvalSystemSMPL):
    """Original ACT controller with exact 48D observations and stop-on-stale."""

    def __init__(
        self,
        *args,
        dry_run: bool,
        sensor_stale_ms: float,
        action_stale_ms: float,
        max_action_abs: float,
        hand_min: float,
        hand_max: float,
        splice_overlap_steps: int,
        splice_old_weight: float,
        **kwargs,
    ):
        self.dry_run = bool(dry_run)
        self.sensor_stale_s = float(sensor_stale_ms) / 1000.0
        self.action_stale_s = float(action_stale_ms) / 1000.0
        self.max_action_abs = float(max_action_abs)
        self.hand_min = float(hand_min)
        self.hand_max = float(hand_max)
        self.splice_overlap_steps = max(0, int(splice_overlap_steps))
        self.splice_old_weight = float(splice_old_weight)
        self._latest_obs_time = 0.0
        self._last_chunk_time = 0.0
        self._fault_reason = ""
        self._last_obs_log = 0.0
        self._last_dry_log = 0.0
        self._last_hand_clip_log = 0.0
        super().__init__(*args, **kwargs)

    def _sensor_age_s(self) -> float:
        return max(float(self.lowstate.age_s), float(self.img_stream.age_s))

    def _trip(self, reason: str) -> None:
        if reason == self._fault_reason and not self._publishing:
            return
        self._fault_reason = reason
        self._publishing = False
        self._infer_event.clear()
        self.action_buf.replace([])
        self._reset_last_action_state()
        logger.error(
            "SAFETY STOP: %s. Commands stopped; FSM 505 is left holding. "
            "Press p to return to FSM 801 before investigating.",
            reason,
        )

    def _validate_chunk(self, chunk: np.ndarray) -> np.ndarray:
        chunk = np.asarray(chunk, dtype=np.float64)
        if chunk.ndim != 2 or chunk.shape[0] < 1 or chunk.shape[1] != ACTION_DIM:
            raise ValueError(f"action chunk shape={chunk.shape}, expected (N, {ACTION_DIM})")
        if not np.isfinite(chunk).all():
            raise ValueError("action chunk contains NaN or Inf")
        if float(np.max(np.abs(chunk))) > self.max_action_abs:
            raise ValueError(
                f"abs(action)={float(np.max(np.abs(chunk))):.3f} exceeds "
                f"--max-action-abs={self.max_action_abs:.3f}"
            )
        quat_norms = np.linalg.norm(chunk[:, 72:76], axis=1)
        if not np.isfinite(quat_norms).all() or float(quat_norms.min()) < 0.25:
            raise ValueError(
                f"invalid body quaternion norm range "
                f"[{float(quat_norms.min()):.3f}, {float(quat_norms.max()):.3f}]"
            )
        hands = chunk[:, SMPL_DIM:ACTION_DIM]
        if float(hands.min()) < self.hand_min or float(hands.max()) > self.hand_max:
            raise ValueError(
                f"hand action range [{float(hands.min()):.3f}, {float(hands.max()):.3f}] "
                f"outside [{self.hand_min:.3f}, {self.hand_max:.3f}]"
            )
        clipped_hands = np.clip(hands, 0.0, 1.0)
        if not np.array_equal(clipped_hands, hands):
            now = time.monotonic()
            if now - self._last_hand_clip_log >= 2.0:
                logger.warning(
                    "[Safety] clipped BrainCo output [%.3f, %.3f] -> [0, 1]",
                    float(hands.min()),
                    float(hands.max()),
                )
                self._last_hand_clip_log = now
            chunk = chunk.copy()
            chunk[:, SMPL_DIM:ACTION_DIM] = clipped_hands
        return chunk

    def _obs_thread(self) -> None:
        while self._running:
            started = time.monotonic()
            try:
                head, wrist = self.img_stream.get_images()
                robot_state36 = self.lowstate.joint_pos
                hand_state = self.hand.get_hand_state()
                observation = build_observation48(
                    head,
                    wrist,
                    robot_state36,
                    hand_state,
                )
                with self._obs_lock:
                    self._latest_obs = observation
                    self._latest_obs_time = time.monotonic()

                now = time.monotonic()
                if now - self._last_obs_log >= 2.0:
                    state = observation[STATE_KEY]
                    logger.info(
                        "[Obs] image=%s state=%s root_xyz=%s quat=%s sensor_age=%.0fms",
                        observation[IMAGE_KEY].shape,
                        state.shape,
                        np.round(state[:3], 4).tolist(),
                        np.round(state[3:7], 4).tolist(),
                        self._sensor_age_s() * 1000.0,
                    )
                    self._last_obs_log = now
            except Exception as exc:
                logger.warning("[Obs] %s", exc)
            time.sleep(max(0.0, self.dt - (time.monotonic() - started)))

    def _infer_thread(self) -> None:
        while self._running:
            if not self._infer_event.wait(timeout=0.2):
                continue
            self._infer_event.clear()
            if not self._publishing:
                continue
            if self._sensor_age_s() > self.sensor_stale_s:
                self._trip(
                    f"sensor age {self._sensor_age_s() * 1000.0:.0f}ms exceeds "
                    f"{self.sensor_stale_s * 1000.0:.0f}ms"
                )
                continue

            with self._obs_lock:
                observation = self._latest_obs
            if observation is None:
                continue

            started = time.monotonic()
            self._infer_busy.set()
            try:
                chunk = self._validate_chunk(self.policy.predict_chunk(observation))
                elapsed = time.monotonic() - started
                source_length = len(chunk)
                chunk = base.resample_action_chunk_to_fps(
                    chunk,
                    self.action_fps,
                    self.frequency,
                )
                skipped = 0
                # Nothing is being played while the first CUDA inference warms
                # up, so its wall time must not advance into the first chunk.
                # For later replans, compensate only for actions that continued
                # playing while inference was in flight.
                with self._action_state_lock:
                    had_published_action = self._has_last_action
                if self.latency_compensation and had_published_action:
                    skipped = min(
                        int(round(elapsed / self.dt)),
                        max(0, len(chunk) - 1),
                    )
                    chunk = chunk[skipped:]
                chunk = self._validate_chunk(chunk)

                if self._publishing:
                    overlap = 0
                    raw_delta = 0.0
                    spliced_delta = 0.0
                    if self.splice_overlap_steps > 0:
                        chunk, overlap, raw_delta, spliced_delta = (
                            self.action_buf.replace_spliced(
                                chunk,
                                overlap_steps=self.splice_overlap_steps,
                                old_weight=self.splice_old_weight,
                                validator=self._validate_chunk,
                            )
                        )
                    else:
                        chunk = self._blend_chunk_from_last_action(chunk)
                        chunk = self._validate_chunk(chunk)
                        self.action_buf.replace(chunk)
                    self._last_chunk_time = time.monotonic()
                logger.info(
                    "[Infer] src=%d@%.1fHz queue=%d@%.1fHz skip=%d latency=%.0fms "
                    "splice=%d boundary_mae=%.5f->%.5f",
                    source_length,
                    self.action_fps,
                    len(chunk),
                    self.frequency,
                    skipped,
                    elapsed * 1000.0,
                    overlap,
                    raw_delta,
                    spliced_delta,
                )
            except Exception as exc:
                logger.exception("[Infer] failed")
                self._trip(f"inference/action validation failed: {exc}")
            finally:
                self._infer_busy.clear()

    def _control_tick(self) -> None:
        if not self._publishing:
            return

        sensor_age = self._sensor_age_s()
        if sensor_age > self.sensor_stale_s:
            self._trip(
                f"sensor age {sensor_age * 1000.0:.0f}ms exceeds "
                f"{self.sensor_stale_s * 1000.0:.0f}ms"
            )
            return
        if (
            self._last_chunk_time > 0.0
            and time.monotonic() - self._last_chunk_time > self.action_stale_s
        ):
            self._trip(
                f"action chunk age {(time.monotonic() - self._last_chunk_time) * 1000.0:.0f}ms "
                f"exceeds {self.action_stale_s * 1000.0:.0f}ms"
            )
            return

        action = self.action_buf.pop()
        if action is None:
            with self._action_state_lock:
                had_action = self._has_last_action
            if had_action:
                self._trip("action buffer exhausted")
            elif not self._infer_busy.is_set() and not self._infer_event.is_set():
                self._infer_event.set()
            return

        try:
            action = self._validate_chunk(np.asarray(action)[None, :])[0]
        except Exception as exc:
            self._trip(f"invalid control frame: {exc}")
            return

        with self._action_state_lock:
            self._last_action = action.copy()
            self._has_last_action = True
            self._logged_waiting_first_action = False

        if self.action_buf.size() <= self.replan_threshold:
            if not self._infer_busy.is_set() and not self._infer_event.is_set():
                self._infer_event.set()

        body = action[:SMPL_DIM].copy()
        body[72:76] = normalize_quat_wxyz(body[72:76])
        self.fsm_pub.publish_smpl(body)
        self.hand.send_cmd(action[SMPL_DIM:ACTION_DIM])

        if self.dry_run and time.monotonic() - self._last_dry_log >= 1.0:
            logger.info(
                "[DRY-RUN action] body=[%.3f, %.3f] quat_norm=%.3f hand=[%.3f, %.3f] queue=%d",
                float(body.min()),
                float(body.max()),
                float(np.linalg.norm(body[72:76])),
                float(action[82:94].min()),
                float(action[82:94].max()),
                self.action_buf.size(),
            )
            self._last_dry_log = time.monotonic()

    def _start_policy(self) -> None:
        if not self._fsm_active:
            logger.warning("Press 'p' first to enter FSM 505%s.", " simulation" if self.dry_run else "")
            return
        self.lowstate.reset_reference()
        with self._obs_lock:
            self._latest_obs = None
            self._latest_obs_time = 0.0
        self._start_workers()
        self.policy.reset()
        self.action_buf.replace([])
        self._reset_last_action_state()
        self._fault_reason = ""
        self._last_chunk_time = 0.0
        self._publishing = True
        self._infer_event.set()
        logger.info(">>> %s ON <<<", "DRY-RUN INFERENCE" if self.dry_run else "PUBLISH")

    def _stop_policy(self) -> None:
        self._publishing = False
        self._infer_event.clear()
        self.action_buf.replace([])
        self._reset_last_action_state()
        self._last_chunk_time = 0.0
        logger.info(">>> %s OFF <<<", "DRY-RUN INFERENCE" if self.dry_run else "PUBLISH")

    def run(self) -> None:
        self._wait_sensors()
        mode = "DRY-RUN (NO BODY/HAND COMMANDS)" if self.dry_run else "LIVE CONTROL"
        print("\n" + "=" * 72)
        print(f"  ACT 48D state / 94D action / one 480x2560 input — {mode}")
        print("  p = enter/leave FSM505   k = inference on/off   q = quit")
        print("=" * 72 + "\n")

        old_terminal = termios.tcgetattr(sys.stdin) if sys.stdin.isatty() else None
        if old_terminal:
            tty.setcbreak(sys.stdin.fileno())
        try:
            self._loop48()
        finally:
            if old_terminal:
                termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_terminal)
            self._running = False
            self._publishing = False
            self.action_buf.replace([])
            self.fsm_pub.stop()
            self.img_stream.shutdown()

    def _loop48(self) -> None:
        next_tick = time.monotonic()
        last_key_time: dict[str, float] = {}

        def key_allowed(key: str) -> bool:
            now = time.monotonic()
            if now - last_key_time.get(key, 0.0) < 0.5:
                return False
            last_key_time[key] = now
            return True

        while True:
            key = None
            if sys.stdin.isatty() and select.select([sys.stdin], [], [], 0)[0]:
                key = sys.stdin.read(1)

            if key == "q" and key_allowed("q"):
                logger.info("Quit requested")
                break
            if key == "p" and key_allowed("p"):
                if not self._fsm_active:
                    self.action_buf.replace([])
                    self._reset_last_action_state()
                    self.lowstate.reset_reference()
                    self._enter_fsm505()
                    self._fsm_active = True
                    next_tick = time.monotonic()
                    logger.info(">>> FSM 505%s <<<", " SIMULATED" if self.dry_run else "")
                else:
                    self._stop_policy()
                    self._fsm_active = False
                    self.fsm_pub.stop()
                    logger.info(">>> FSM 801%s <<<", " SIMULATED" if self.dry_run else "")
            elif key == "k" and key_allowed("k"):
                if self._publishing:
                    self._stop_policy()
                else:
                    self._start_policy()

            if self._fsm_active:
                self._control_tick()
                next_tick += self.dt
                sleep_time = next_tick - time.monotonic()
                if sleep_time > 0.0:
                    time.sleep(sleep_time)
                else:
                    next_tick = time.monotonic()
            else:
                time.sleep(0.05)


def run_self_test(_checkpoint: Path, root_xyz: np.ndarray) -> None:
    head = np.zeros((480, 1280, 3), dtype=np.uint8)
    wrist = np.zeros((480, 1280, 3), dtype=np.uint8)
    # Distinct blocks also verify the required left-to-right concatenation.
    head[:, :640, 2] = 255
    head[:, 640:, 1] = 255
    wrist[:, :640, 0] = 255
    wrist[:, 640:, :] = 127
    state36 = np.concatenate(
        [
            np.asarray(root_xyz, dtype=np.float32),
            np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            np.zeros(JOINT_DIM, dtype=np.float32),
        ]
    )
    observation = build_observation48(
        head,
        wrist,
        state36,
        np.zeros(HAND_DIM, dtype=np.float32),
    )
    assert set(observation) == {IMAGE_KEY, STATE_KEY}
    assert observation[IMAGE_KEY].shape == IMAGE_SHAPE
    assert observation[STATE_KEY].shape == (STATE_DIM,)
    assert observation[IMAGE_KEY].dtype == np.float32
    assert observation[STATE_KEY].dtype == np.float32
    logger.info(
        "SELF-TEST PASS: keys=%s image=%s state=%s",
        sorted(observation),
        observation[IMAGE_KEY].shape,
        observation[STATE_KEY].shape,
    )


def run_preflight(
    network_interface: str,
    server_address: str,
    image_port: int,
    root_xyz: np.ndarray,
) -> None:
    """Check DDS LowState and the image stream without creating command writers."""
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize

    print(f"[Preflight] DDS interface: {network_interface}")
    ChannelFactoryInitialize(0, network_interface)
    lowstate = LiveStateReader48(root_xyz=root_xyz)
    images = TimestampedImageStream(server_address, image_port)
    try:
        lowstate_ok = lowstate.wait_for_data(5.0)
        image_ok = images.wait_for_data(10.0)
        print(f"[Preflight] rt/lowstate: {'OK' if lowstate_ok else 'TIMEOUT'}")
        print(
            f"[Preflight] image {server_address}:{image_port}: "
            f"{'OK' if image_ok else 'TIMEOUT'}"
        )
        if not lowstate_ok or not image_ok:
            raise SystemExit(2)

        head, wrist = images.get_images()
        observation = build_observation48(
            head,
            wrist,
            lowstate.joint_pos,
            np.zeros(HAND_DIM, dtype=np.float32),
        )
        print(
            f"[Preflight] observation: image={observation[IMAGE_KEY].shape} "
            f"state={observation[STATE_KEY].shape}"
        )
        print("[Preflight] PASS (read-only; no command writers were created)")
    finally:
        images.shutdown()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ACT 48D-state / one 480x2560 image / 94D SMPL deployment adapter"
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--net", default="enp131s0", help="DDS network interface")
    parser.add_argument(
        "--eef",
        default="brainco_hand",
        choices=["brainco_hand", "none"],
    )
    parser.add_argument("--server", default="192.168.123.164")
    parser.add_argument("--port", default=5555, type=int)
    parser.add_argument("--freq", default=30.0, type=float)
    parser.add_argument("--action-fps", default=30.0, type=float)
    parser.add_argument("--max-action-steps", default=30, type=int)
    parser.add_argument("--replan-threshold", default=15, type=int)
    parser.add_argument(
        "--chunk-blend-frames",
        default=0,
        type=int,
        help="Legacy constant-pose blend; normally keep 0 when temporal splice is enabled",
    )
    parser.add_argument(
        "--splice-overlap-steps",
        default=15,
        type=int,
        help="Blend this many unplayed old-plan frames with each new ACT chunk",
    )
    parser.add_argument(
        "--splice-old-weight",
        default=0.80,
        type=float,
        help="Old-plan weight at a chunk boundary, decaying to zero over the overlap",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-latency-compensation", action="store_true")
    camera_mode = parser.add_mutually_exclusive_group()
    camera_mode.add_argument("--show-camera", dest="show_camera", action="store_true")
    camera_mode.add_argument("--no-camera", dest="show_camera", action="store_false")
    parser.set_defaults(show_camera=True)
    parser.add_argument("--camera-max-width", default=1600, type=int)

    parser.add_argument("--root-x", default=0.0, type=float)
    parser.add_argument("--root-y", default=0.0, type=float)
    parser.add_argument(
        "--root-z",
        default=0.78956384,
        type=float,
        help="Fixed root height; default is the training-state median",
    )
    parser.add_argument(
        "--accept-fixed-root",
        action="store_true",
        help="Required for --live: acknowledge that LowState has no root xyz",
    )

    parser.add_argument("--sensor-stale-ms", default=250.0, type=float)
    parser.add_argument("--action-stale-ms", default=750.0, type=float)
    parser.add_argument("--max-action-abs", default=3.0, type=float)
    parser.add_argument(
        "--hand-min",
        default=-0.25,
        type=float,
        help="Hard safety bound before BrainCo outputs are clipped to [0, 1]",
    )
    parser.add_argument(
        "--hand-max",
        default=1.25,
        type=float,
        help="Hard safety bound before BrainCo outputs are clipped to [0, 1]",
    )

    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        dest="live",
        action="store_false",
        help="Infer from live sensors but never switch FSM or send body/hand commands (default)",
    )
    mode.add_argument(
        "--live",
        dest="live",
        action="store_true",
        help="Enable real FSM/body/hand commands",
    )
    parser.set_defaults(live=False)

    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Validate checkpoint and synthetic observation shapes without robot I/O",
    )
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Read-only DDS/image/input check; do not load ACT or create command writers",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint = verify_checkpoint_contract(args.checkpoint)
    root_xyz = np.array([args.root_x, args.root_y, args.root_z], dtype=np.float64)

    if args.self_test:
        run_self_test(checkpoint, root_xyz)
        return

    if args.preflight:
        run_preflight(args.net, args.server, args.port, root_xyz)
        return

    if args.live and not args.accept_fixed_root:
        raise SystemExit(
            "Refusing live control: LowState does not provide training-equivalent root xyz. "
            "Run dry-run first, then pass --live --accept-fixed-root if the fixed root "
            "approximation has been reviewed."
        )
    if args.replan_threshold < 0 or args.replan_threshold >= args.max_action_steps:
        raise SystemExit("--replan-threshold must be in [0, --max-action-steps)")
    if args.splice_overlap_steps < 0:
        raise SystemExit("--splice-overlap-steps must be non-negative")
    if not 0.0 <= args.splice_old_weight <= 1.0:
        raise SystemExit("--splice-old-weight must be in [0, 1]")
    if args.sensor_stale_ms <= 0.0 or args.action_stale_ms <= 0.0:
        raise SystemExit("stale timeouts must be positive")

    dry_run = not args.live
    if dry_run and args.eef != "none":
        logger.warning(
            "Dry-run forces --eef none because the existing BrainCo controller starts a "
            "command thread during construction"
        )

    # Patch only this process's imported module globals. The original source file
    # remains unchanged on disk.
    base.STATE_DIM = STATE_DIM
    base.LowStateReader = lambda: LiveStateReader48(root_xyz=root_xyz)
    base.ImageStream = TimestampedImageStream
    base.build_observation = build_observation48
    base.LocalACTPolicy = LocalACTPolicy48
    base.RTCActionBuffer = SpliceActionBuffer
    if dry_run:
        base.FSMSmplPublisher = DryRunPublisher
        base.HandController = NullHandController

    logger.warning(
        "%s root_xyz=%s. root x/y are fixed because rt/lowstate has no translation.",
        "LIVE" if args.live else "DRY-RUN",
        root_xyz.tolist(),
    )

    viewer = CameraViewerProcess(
        enabled=args.show_camera,
        server=args.server,
        port=args.port,
        title="G1 Robot View - ACT (robot keys are in terminal)",
        max_width=args.camera_max_width,
    )
    with viewer:
        system = SafeEvalSystem48(
            checkpoint=str(checkpoint),
            network_interface=args.net,
            eef_type=args.eef if args.live else "none",
            server_address=args.server,
            image_port=args.port,
            frequency=args.freq,
            action_fps=args.action_fps,
            replan_threshold=args.replan_threshold,
            chunk_blend_frames=args.chunk_blend_frames,
            max_action_steps=args.max_action_steps,
            device=args.device,
            latency_compensation=not args.no_latency_compensation,
            dry_run=dry_run,
            sensor_stale_ms=args.sensor_stale_ms,
            action_stale_ms=args.action_stale_ms,
            max_action_abs=args.max_action_abs,
            hand_min=args.hand_min,
            hand_max=args.hand_max,
            splice_overlap_steps=args.splice_overlap_steps,
            splice_old_weight=args.splice_old_weight,
        )
        system.run()


if __name__ == "__main__":
    main()
