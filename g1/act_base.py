"""Shared G1 DDS, camera, FSM and ACT control primitives."""
from __future__ import annotations

import json
import logging
import os
import select
import sys
import termios
import threading
import time
import tty
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import zmq

import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Action / state dimensions
STATE_DIM      = 41
ACTION_DIM     = 94
SMPL_FRAME_DIM = 82
HAND_DIM       = 12


def normalize_quat_wxyz(quat: np.ndarray) -> np.ndarray:
    """Return a normalized wxyz quaternion; keep input if norm is invalid."""
    q = np.asarray(quat, dtype=np.float64).copy()
    norm = np.linalg.norm(q)
    return q / norm if norm > 1e-6 else q


def relative_quat_wxyz(reference: np.ndarray, current: np.ndarray) -> np.ndarray:
    """Return reference^-1 * current for normalized wxyz quaternions."""
    rw, rx, ry, rz = normalize_quat_wxyz(reference)
    cw, cx, cy, cz = normalize_quat_wxyz(current)
    # Hamilton product conjugate(reference) * current.
    result = np.array(
        [
            rw * cw + rx * cx + ry * cy + rz * cz,
            rw * cx - rx * cw - ry * cz + rz * cy,
            rw * cy + rx * cz - ry * cw - rz * cx,
            rw * cz - rx * cy + ry * cx - rz * cw,
        ],
        dtype=np.float64,
    )
    return normalize_quat_wxyz(result)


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


def resample_action_chunk_to_fps(chunk: np.ndarray, src_fps: float, dst_fps: float) -> np.ndarray:
    """Resample an action chunk to dst_fps; quaternion [72:76] uses SLERP."""
    chunk = np.asarray(chunk, dtype=np.float64)
    if len(chunk) <= 1 or src_fps <= 0 or dst_fps <= 0 or abs(src_fps - dst_fps) < 1e-6:
        return chunk.copy()

    out_len = max(1, int(round(len(chunk) * dst_fps / src_fps)))
    out = np.empty((out_len, chunk.shape[1]), dtype=np.float64)
    max_src_t = (len(chunk) - 1) / src_fps
    for i in range(out_len):
        src_t = min(i / dst_fps, max_src_t)
        left = int(np.floor(src_t * src_fps))
        right = min(left + 1, len(chunk) - 1)
        alpha = src_t * src_fps - left
        out[i] = (1.0 - alpha) * chunk[left] + alpha * chunk[right]
        out[i, 72:76] = slerp_quat_wxyz(chunk[left, 72:76], chunk[right, 72:76], alpha)
    return out


# ==============================================================================
# ACT Policy wrapper
# ==============================================================================

class LocalACTPolicy:
    """Loads an ACT checkpoint and runs predict_action_chunk()."""

    def __init__(self, checkpoint_path: str, device: str = "cuda", max_action_steps: int = 30):
        from lerobot.policies.act.modeling_act import ACTPolicy
        from lerobot.processor.pipeline import DataProcessorPipeline

        pretrained_dir = Path(checkpoint_path) / "pretrained_model"
        logger.info("Loading ACT policy from %s", pretrained_dir)
        self.policy = ACTPolicy.from_pretrained(str(pretrained_dir))
        self.policy.to(device)
        self.policy.eval()
        self.device = device
        self.max_action_steps = max(1, int(max_action_steps))

        pre_path  = pretrained_dir / "policy_preprocessor.json"
        post_path = pretrained_dir / "policy_postprocessor.json"
        self.preprocessor  = (
            DataProcessorPipeline.from_pretrained(str(pretrained_dir), config_filename="policy_preprocessor.json")
            if pre_path.exists() else None
        )
        self.postprocessor = (
            DataProcessorPipeline.from_pretrained(str(pretrained_dir), config_filename="policy_postprocessor.json")
            if post_path.exists() else None
        )
        if self.postprocessor is None:
            raise RuntimeError(
                f"Missing {post_path}; refusing to publish normalized policy actions to the robot."
            )
        self._logged_action_stats = False
        logger.info(
            "ACT loaded  chunk_size=%d  model_n_action_steps=%d  deploy_n_action_steps=%d  action=%dD  postprocessor=ON",
            self.policy.config.chunk_size,
            self.policy.config.n_action_steps,
            min(self.max_action_steps, self.policy.config.n_action_steps),
            ACTION_DIM,
        )

    def reset(self) -> None:
        self.policy.reset()

    @torch.no_grad()
    def predict_chunk(self, observation: dict) -> np.ndarray:
        """Forward pass → (n_action_steps, 94) numpy."""
        if self.preprocessor is not None:
            observation = self.preprocessor(observation)

        batch: dict = {}
        for k, v in observation.items():
            if isinstance(v, np.ndarray):
                v = torch.from_numpy(v)
            if isinstance(v, torch.Tensor):
                v = v.float().to(self.device)
                if k.startswith("observation.images") and v.ndim == 3:
                    v = v.unsqueeze(0)   # (C,H,W) → (1,C,H,W)
                elif v.ndim == 1:
                    v = v.unsqueeze(0)   # (D,) → (1,D)
            batch[k] = v

        actions = self.policy.predict_action_chunk(batch)  # (1, chunk_size, 94)
        actions = actions.squeeze(0)

        if self.postprocessor is not None:
            actions = self.postprocessor({"action": actions})["action"]

        deploy_steps = min(self.max_action_steps, self.policy.config.n_action_steps)
        actions = actions[:deploy_steps]
        if actions.shape[-1] != ACTION_DIM:
            raise RuntimeError(f"Expected {ACTION_DIM}D action after postprocess, got {actions.shape[-1]}D")

        actions_np = actions.cpu().numpy()
        if not self._logged_action_stats:
            first = actions_np[0]
            logger.info(
                "[ActionStats] postprocessed action: body82=[%.3f, %.3f] quat_norm=%.3f wrist6=[%.3f, %.3f] hand12=[%.3f, %.3f]",
                float(first[:SMPL_FRAME_DIM].min()),
                float(first[:SMPL_FRAME_DIM].max()),
                float(np.linalg.norm(first[72:76])),
                float(first[76:82].min()),
                float(first[76:82].max()),
                float(first[82:94].min()),
                float(first[82:94].max()),
            )
            self._logged_action_stats = True
        return actions_np  # (n_action_steps, 94)


# ==============================================================================
# Thread-safe action buffer
# ==============================================================================

class RTCActionBuffer:
    """New chunks REPLACE remaining actions (real-time control pattern)."""

    def __init__(self):
        self._lock  = threading.Lock()
        self._queue: deque[np.ndarray] = deque()

    def replace(self, chunk) -> None:
        with self._lock:
            self._queue.clear()
            for a in chunk:
                self._queue.append(a)

    def pop(self) -> np.ndarray | None:
        with self._lock:
            return self._queue.popleft() if self._queue else None

    def size(self) -> int:
        with self._lock:
            return len(self._queue)


# ==============================================================================
# LowState reader (joint positions only)
# ==============================================================================

class LowStateReader:
    def __init__(self):
        from unitree_sdk2py.core.channel import ChannelSubscriber
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_ as LowStateHG

        self._joint_pos  = np.zeros(29, dtype=np.float64)
        self._raw_imu_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self._reference_imu_quat: np.ndarray | None = None
        self._relative_imu_quat = self._raw_imu_quat.copy()
        self._lock       = threading.Lock()
        self._received   = threading.Event()
        self._last_received_time = 0.0

        sub = ChannelSubscriber("rt/lowstate", LowStateHG)
        sub.Init(self._callback, 10)

    def _callback(self, msg) -> None:
        joints = np.array([msg.motor_state[i].q for i in range(29)], dtype=np.float64)
        imu_quat = normalize_quat_wxyz(np.asarray(msg.imu_state.quaternion, dtype=np.float64))
        with self._lock:
            self._joint_pos[:] = joints
            self._raw_imu_quat[:] = imu_quat
            if self._reference_imu_quat is None:
                self._reference_imu_quat = imu_quat.copy()
            self._relative_imu_quat[:] = relative_quat_wxyz(
                self._reference_imu_quat,
                imu_quat,
            )
            self._last_received_time = time.monotonic()
        self._received.set()

    def wait_for_data(self, timeout: float = 5.0) -> bool:
        return self._received.wait(timeout=timeout)

    @property
    def joint_pos(self) -> np.ndarray:
        with self._lock:
            return self._joint_pos.copy()

    @property
    def imu_quat(self) -> np.ndarray:
        """Episode-relative IMU quaternion in the training wxyz convention."""
        with self._lock:
            return self._relative_imu_quat.copy()

    @property
    def raw_imu_quat(self) -> np.ndarray:
        """Absolute onboard-IMU quaternion (wxyz), used to align odometry."""
        with self._lock:
            return self._raw_imu_quat.copy()

    def reset_imu_reference(self) -> None:
        """Make the current IMU attitude the identity reference for a new rollout."""
        with self._lock:
            self._reference_imu_quat = self._raw_imu_quat.copy()
            self._relative_imu_quat[:] = np.array(
                [1.0, 0.0, 0.0, 0.0], dtype=np.float64
            )
        logger.info("LowState IMU reference reset; model root quaternion starts at identity")

    def age(self) -> float:
        with self._lock:
            received_time = self._last_received_time
        if received_time <= 0:
            return float("inf")
        return time.monotonic() - received_time


# ==============================================================================
# Image stream (ZMQ, 4-camera stitched)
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
# Hand controller
# ==============================================================================

class HandController:
    """Thin wrapper supporting brainco_hand, dex1, and inspire_hand types."""

    def __init__(self, eef_type: str = "brainco_hand"):
        self.eef_type = eef_type
        self._ctrl = None
        if eef_type == "brainco_hand":
            from eef.brainco.brainco import Brainco
            self._ctrl = Brainco()
        else:
            logger.warning("Unknown eef_type '%s', hand control disabled.", eef_type)

        if self._ctrl is not None:
            self._ctrl.set_gripper_ratios(0.0, 0.0)
            logger.info("HandController initialized: %s", eef_type)

    def send_cmd(self, hand_cmd: np.ndarray) -> None:
        if self._ctrl is None or hand_cmd is None:
            return
        cmd = np.asarray(hand_cmd, dtype=np.float64).ravel()
        if cmd.size == 12:
            if self.eef_type == "inspire_hand":
                self._ctrl.set_hand_targets(cmd * 1000.0)
            else:
                self._ctrl.set_hand_targets(cmd)
        elif cmd.size == 2:
            self._ctrl.set_gripper_ratios(float(cmd[0]), float(cmd[1]))

    def get_hand_state(self) -> np.ndarray:
        if self._ctrl is None:
            return np.zeros(HAND_DIM, dtype=np.float64)
        try:
            l, r = self._ctrl.get_hand_states()
            return np.concatenate([np.asarray(l), np.asarray(r)]).astype(np.float64)
        except Exception:
            return np.zeros(HAND_DIM, dtype=np.float64)


# ==============================================================================
# FSM 505 SMPL publisher
# ==============================================================================

class FSMSmplPublisher:
    """Publishes 82D pico_smpl frames to rt/fsm/teleop/cmd with name='pico_smpl'."""

    def __init__(self):
        from unitree_sdk2py.core.channel import ChannelPublisher
        from unitree_sdk2py.idl.std_msgs.msg.dds_ import String_
        from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient

        self._pub      = ChannelPublisher("rt/fsm/teleop/cmd", String_)
        self._pub.Init()
        self._msg      = String_(data="")
        self._frame_id = 0

        self._loco = LocoClient()
        self._loco.SetTimeout(10.0)
        self._loco.Init()
        self._current_fsm = -1
        logger.info("FSMSmplPublisher ready")

    def switch_fsm(self, fsm_id: int) -> bool:
        logger.info("[FSM] → %d", fsm_id)
        try:
            self._loco.SetTimeout(3.0)
            self._loco.SetFsmId(fsm_id)
            self._loco.SetTimeout(0.01)
            self._current_fsm = fsm_id
            return True
        except Exception as e:
            logger.error("[FSM] switch failed: %s", e)
            return False

    def publish_smpl(self, smpl_82d: np.ndarray) -> None:
        """Publish one 82D pico_smpl frame directly — NO quaternion conversion."""
        frame = np.asarray(smpl_82d, dtype=np.float64).ravel()
        assert frame.size == SMPL_FRAME_DIM, f"Expected 82D, got {frame.size}"
        payload = {
            "frame":    frame.tolist(),
            "frame_id": self._frame_id,
            "name":     "pico_smpl",
        }
        self._frame_id += 1
        self._msg.data = json.dumps(payload, separators=(",", ":"))
        self._pub.Write(self._msg)

    def stop(self) -> None:
        self.switch_fsm(801)


# ==============================================================================
# Observation builder
# ==============================================================================

def bgr_to_chw_float32(img_bgr: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)


def build_observation(
    head_img:   np.ndarray,
    wrist_img:  np.ndarray,
    joint_pos:  np.ndarray,
    hand_state: np.ndarray,
) -> dict[str, np.ndarray]:
    return {
        "observation.images.cam_left_high":   bgr_to_chw_float32(head_img[:, :640]),
        "observation.images.cam_right_high":  bgr_to_chw_float32(head_img[:, 640:]),
        "observation.images.cam_left_wrist":  bgr_to_chw_float32(wrist_img[:, :640]),
        "observation.images.cam_right_wrist": bgr_to_chw_float32(wrist_img[:, 640:]),
        "observation.state": np.concatenate([
            joint_pos[:29].astype(np.float32),
            hand_state[:HAND_DIM].astype(np.float32),
        ]),
    }


# ==============================================================================
# Keyboard helper
# ==============================================================================

def _getch_nonblock() -> str | None:
    if select.select([sys.stdin], [], [], 0)[0]:
        return sys.stdin.read(1)
    return None


# ==============================================================================
# Main evaluation system
# ==============================================================================

class EvalSystemSMPL:
    """50 Hz ACT + FSM 505 SMPL control loop."""

    def __init__(
        self,
        checkpoint:         str,
        network_interface:  str   = "eth0",
        eef_type:           str   = "brainco_hand",
        server_address:     str   = "192.168.123.164",
        image_port:         int   = 5555,
        frequency:          float = 50.0,
        action_fps:         float = 30.0,
        replan_threshold:   int   = 15,
        chunk_blend_frames: int   = 2,
        max_action_steps:   int   = 30,
        device:             str   = "cuda",
        latency_compensation: bool = True,
    ):
        self.dt                   = 1.0 / frequency
        self.frequency            = float(frequency)
        self.action_fps           = float(action_fps)
        self.replan_threshold     = replan_threshold
        self.chunk_blend_frames   = max(0, int(chunk_blend_frames))
        self.latency_compensation = latency_compensation
        logger.info(
            "Control config: action_fps=%.1fHz -> publish_fps=%.1fHz, replan_threshold=%d, chunk_blend_frames=%d, max_action_steps=%d",
            self.action_fps,
            frequency,
            self.replan_threshold,
            self.chunk_blend_frames,
            max_action_steps,
        )

        # Load and validate the complete policy before constructing any body or
        # hand command writer. A model/dependency failure must leave the robot
        # control path untouched.
        self.policy = LocalACTPolicy(
            checkpoint,
            device,
            max_action_steps=max_action_steps,
        )

        logger.info("Init DDS on %s", network_interface)
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize
        ChannelFactoryInitialize(0, network_interface)

        self.lowstate    = LowStateReader()
        self.fsm_pub     = FSMSmplPublisher()
        self.img_stream  = ImageStream(server_address, image_port)
        self.hand        = HandController(eef_type)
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
        self._fsm_active  = False
        self._publishing  = False

    # ── threads ──────────────────────────────────────────────────────────────

    def _obs_thread(self) -> None:
        while self._running:
            t0 = time.monotonic()
            try:
                head, wrist = self.img_stream.get_images()
                joints      = self.lowstate.joint_pos
                hand        = self.hand.get_hand_state()
                obs = build_observation(head, wrist, joints, hand)
                with self._obs_lock:
                    self._latest_obs = obs
            except Exception as e:
                logger.debug("[Obs] %s", e)
            time.sleep(max(0.0, self.dt - (time.monotonic() - t0)))

    def _infer_thread(self) -> None:
        while self._running:
            if not self._infer_event.wait(timeout=1.0):
                continue
            self._infer_event.clear()
            if not self._publishing:
                continue
            with self._obs_lock:
                obs = self._latest_obs
            if obs is None:
                continue
            t0 = time.monotonic()
            self._infer_busy.set()
            try:
                chunk = self.policy.predict_chunk(obs)   # (n, 94) at action_fps
                elapsed = time.monotonic() - t0
                src_len = len(chunk)
                chunk = resample_action_chunk_to_fps(chunk, self.action_fps, self.frequency)
                skip = 0
                if self.latency_compensation:
                    skip = min(int(round(elapsed / self.dt)), max(0, len(chunk) - 1))
                    chunk = chunk[skip:]
                if self._publishing:
                    chunk = self._blend_chunk_from_last_action(chunk)
                    self.action_buf.replace(chunk)
                logger.debug(
                    "[Infer] src=%d@%.1fHz -> q=%d@%.1fHz skip=%d %.0fms",
                    src_len,
                    self.action_fps,
                    len(chunk),
                    self.frequency,
                    skip,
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

    def _start_workers(self) -> None:
        if self._threads_ok:
            return
        self._running = True
        threading.Thread(target=self._obs_thread,   daemon=True, name="Obs").start()
        threading.Thread(target=self._infer_thread, daemon=True, name="Infer").start()
        self._threads_ok = True

    # ── init helpers ─────────────────────────────────────────────────────────

    def _wait_sensors(self) -> None:
        logger.info("Waiting for LowState...")
        if not self.lowstate.wait_for_data(5.0):
            raise RuntimeError("LowState timeout")
        logger.info("Waiting for images...")
        if not self.img_stream.wait_for_data(10.0):
            raise RuntimeError("Image stream timeout")
        logger.info("Sensors OK")

    def _enter_fsm505(self) -> None:
        if not self.fsm_pub.switch_fsm(505):
            raise RuntimeError("Cannot switch to FSM 505")
        # Do NOT publish a zero 82D frame — zeros would drive the robot to origin.
        # FSM 505 holds its own pose internally until the first pico_smpl arrives.
        logger.info("FSM 505 active.  Press 'k' to start inference.")

    # ── control tick ─────────────────────────────────────────────────────────

    def _control_tick(self) -> None:
        # Before inference starts (_publishing=False), send nothing at all.
        # FSM 505 holds the robot's own pose internally.
        if not self._publishing:
            return

        action = self.action_buf.pop()
        if action is None:
            with self._action_state_lock:
                if not self._has_last_action:
                    if not self._logged_waiting_first_action:
                        logger.info("[CtrlTick] waiting for first inferred action; publishing nothing.")
                        self._logged_waiting_first_action = True
                    return
                # Buffer empty mid-inference: hold last published frame
                action = self._last_action.copy()
        else:
            action = np.asarray(action, dtype=np.float64)
            with self._action_state_lock:
                self._last_action = action.copy()
                self._has_last_action = True
                self._logged_waiting_first_action = False

        if self.action_buf.size() <= self.replan_threshold:
            if not self._infer_busy.is_set() and not self._infer_event.is_set():
                self._infer_event.set()

        # Publish 82D SMPL body frame
        # Normalize the body quaternion [72:76] before publishing
        smpl_frame = action[:SMPL_FRAME_DIM].copy()
        smpl_frame[72:76] = normalize_quat_wxyz(smpl_frame[72:76])
        self.fsm_pub.publish_smpl(smpl_frame)

        # Send hand command
        self.hand.send_cmd(action[SMPL_FRAME_DIM:SMPL_FRAME_DIM + HAND_DIM])

    # ── main loop ────────────────────────────────────────────────────────────

    def run(self) -> None:
        self._wait_sensors()

        print("\n" + "=" * 58)
        print("  ACT SMPL 94D — FSM 505")
        print("  p = FSM505/801    k = publish on/off    q = quit")
        print("=" * 58 + "\n")

        old = termios.tcgetattr(sys.stdin) if sys.stdin.isatty() else None
        if old:
            tty.setcbreak(sys.stdin.fileno())
        try:
            self._loop()
        finally:
            if old:
                termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old)
            self._running = False
            self._publishing = False
            self.fsm_pub.stop()
            self.img_stream.shutdown()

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
                    self._publishing = False
                    self._fsm_active = False
                    self.action_buf.replace([])
                    self._reset_last_action_state()
                    self.fsm_pub.stop()
                    logger.info(">>> FSM 801 <<<")

            elif key == "k":
                if not self._fsm_active:
                    logger.warning("Press 'p' first to enter FSM 505.")
                elif not self._publishing:
                    self._start_workers()
                    self.policy.reset()
                    self.action_buf.replace([])
                    self._reset_last_action_state()
                    self._publishing = True
                    self._infer_event.set()
                    logger.info(">>> PUBLISH ON <<<")
                else:
                    self._publishing = False
                    self._infer_event.clear()
                    self._reset_last_action_state()
                    logger.info(">>> PUBLISH OFF <<<")

            if self._fsm_active:
                self._control_tick()
                next_tick += self.dt
                sleep_t = next_tick - time.monotonic()
                if sleep_t > 0:
                    time.sleep(sleep_t)
                else:
                    next_tick = time.monotonic()
            else:
                time.sleep(0.05)


# ==============================================================================
# Entry point
# ==============================================================================

def resolve_checkpoint_path(checkpoint: str) -> str:
    """Resolve a checkpoint path, accepting either a concrete step dir or checkpoints/ parent."""
    path = Path(checkpoint)
    if (path / "pretrained_model").exists():
        return str(path)

    if path.is_dir():
        numeric_steps = [
            p for p in path.iterdir()
            if p.is_dir() and p.name.isdigit() and (p / "pretrained_model").exists()
        ]
        if numeric_steps:
            latest = max(numeric_steps, key=lambda p: int(p.name))
            logger.info("Resolved checkpoint parent %s -> latest step %s", path, latest.name)
            return str(latest)

    raise FileNotFoundError(
        f"Could not resolve checkpoint '{checkpoint}'. Expected a directory containing pretrained_model/ "
        "or a checkpoints/ parent with numeric step subdirectories."
    )
