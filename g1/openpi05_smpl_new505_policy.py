#!/usr/bin/env python3
"""OpenPI pi0.5 client adapter for the common wired G1 SMPL-94D runtime.

The JAX model runs in a separate local process because its dependency stack is
different from the verified Unitree/CycloneDDS control environment.  Only
sensor observations and model actions cross this loopback RPC boundary.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import zmq

from openpi05_rpc import packb, unpackb


LOGGER = logging.getLogger(__name__)

SUPPORTED_STATE_DIMS = (41, 48)
ACTION_DIM = 94
ACTION_HORIZON = 50
MAX_TOKEN_LEN = 200
DEFAULT_CHECKPOINT = "checkpoints/g1/pi05"
DEFAULT_ASSET_ID = "local/lerobot_v2_9.1_black_label_up_and_parcel_sorting"
# Exact task label recorded in the training dataset.  G1BraincoInputs converts
# underscores to the space-separated lowercase prompt used by OpenPI.
DEFAULT_LANG = "orient_label_up_and_transfer_conveyor"


def resolve_checkpoint(checkpoint_path: str, checkpoint_step: str = "latest") -> tuple[Path, int]:
    """Resolve an OpenPI run root or a numeric Orbax checkpoint directory."""
    path = Path(checkpoint_path).expanduser().resolve()
    if (path / "params" / "_METADATA").is_file():
        if not path.name.isdigit():
            raise ValueError(f"OpenPI checkpoint directory must have a numeric name: {path}")
        return path, int(path.name)

    if not path.is_dir():
        raise FileNotFoundError(f"OpenPI checkpoint path does not exist: {path}")
    candidates = sorted(
        (int(child.name), child)
        for child in path.iterdir()
        if child.is_dir() and child.name.isdigit() and (child / "params" / "_METADATA").is_file()
    )
    if not candidates:
        raise FileNotFoundError(f"No numeric OpenPI/Orbax checkpoints found under {path}")
    if checkpoint_step == "latest":
        step, selected = candidates[-1]
    else:
        step = int(checkpoint_step)
        selected = path / str(step)
        if not (selected / "params" / "_METADATA").is_file():
            available = ", ".join(str(item[0]) for item in candidates)
            raise FileNotFoundError(f"Checkpoint step {step} is unavailable; found: {available}")
    return selected, step


def _metadata_shape(tree: dict[str, Any], key: str) -> tuple[int, ...] | None:
    item = tree.get(key)
    if not isinstance(item, dict):
        return None
    shape = item.get("value_metadata", {}).get("write_shape")
    return tuple(shape) if isinstance(shape, list) else None


def inspect_checkpoint_contract(
    checkpoint_path: str,
    checkpoint_step: str = "latest",
    asset_id: str = DEFAULT_ASSET_ID,
) -> dict[str, Any]:
    """Validate the checkpoint without importing JAX or allocating model arrays."""
    checkpoint, step = resolve_checkpoint(checkpoint_path, checkpoint_step)
    metadata_path = checkpoint / "params" / "_METADATA"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    tree = metadata.get("tree_metadata", {})
    required = {
        "('params', 'action_in_proj', 'kernel', 'value')": (ACTION_DIM, 1024),
        "('params', 'action_out_proj', 'kernel', 'value')": (1024, ACTION_DIM),
        "('params', 'time_mlp_in', 'kernel', 'value')": (1024, 1024),
        "('params', 'PaliGemma', 'llm', 'layers', 'attn', 'q_einsum', 'lora_a', 'value')": (
            18,
            8,
            2048,
            16,
        ),
        "('params', 'PaliGemma', 'llm', 'layers', 'attn', 'q_einsum_1', 'lora_a', 'value')": (
            18,
            8,
            1024,
            32,
        ),
    }
    mismatches = {
        key: {"expected": expected, "actual": _metadata_shape(tree, key)}
        for key, expected in required.items()
        if _metadata_shape(tree, key) != expected
    }
    if mismatches:
        raise RuntimeError(f"Unsupported OpenPI pi0.5 checkpoint contract: {mismatches}")

    if any("state_proj" in key for key in tree):
        raise RuntimeError("Checkpoint contains continuous state_proj and appears to be pi0, not pi0.5")

    stats_path = checkpoint / "assets" / Path(asset_id) / "norm_stats.json"
    if not stats_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint normalization statistics: {stats_path}")
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    # openpi.shared.normalize stores the named statistics under this wrapper.
    stats = stats.get("norm_stats", stats)
    state_stats = stats.get("state")
    action_stats = stats.get("actions")
    if not isinstance(state_stats, dict) or not isinstance(action_stats, dict):
        raise RuntimeError(f"Expected state/actions normalization keys in {stats_path}")
    state_dim = len(state_stats.get("mean", []))
    action_dim = len(action_stats.get("mean", []))
    if state_dim not in SUPPORTED_STATE_DIMS or action_dim != ACTION_DIM:
        raise RuntimeError(
            f"Checkpoint stats are {state_dim}D state/{action_dim}D action, "
            f"expected state in {SUPPORTED_STATE_DIMS} and {ACTION_DIM}D action"
        )
    for name, values in (("state", state_stats), ("actions", action_stats)):
        for field in ("mean", "std", "q01", "q99"):
            array = np.asarray(values.get(field), dtype=np.float64)
            if not np.all(np.isfinite(array)):
                raise RuntimeError(f"Non-finite {name}.{field} values in {stats_path}")

    return {
        "checkpoint": str(checkpoint),
        "step": step,
        "asset_id": asset_id,
        "stats_path": str(stats_path),
        "state_dim": state_dim,
        "action_dim": action_dim,
        "action_horizon": ACTION_HORIZON,
        "max_token_len": MAX_TOKEN_LEN,
        "pi05": True,
        "paligemma_variant": "gemma_2b_lora",
        "action_expert_variant": "gemma_300m_lora",
    }


class OpenPi05RemoteSmplPolicy:
    """Return denormalized ``(T,94)`` chunks from the local OpenPI server."""

    supports_native_rtc = False
    state_keys = ("joint_position", "hand_state")

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8014,
        timeout_seconds: float = 120.0,
        max_action_steps: int = ACTION_HORIZON,
    ):
        if not 1 <= max_action_steps <= ACTION_HORIZON:
            raise ValueError(f"max_action_steps must be in [1,{ACTION_HORIZON}]")
        self.endpoint = f"tcp://{host}:{port}"
        self.timeout_ms = int(timeout_seconds * 1000)
        self.max_action_steps = int(max_action_steps)
        self.last_rtc_used = False
        self._prediction_count = 0
        self._context = zmq.Context.instance()
        self._socket: zmq.Socket | None = None
        self._connect()
        metadata = self._rpc({"op": "ping"})
        if not metadata.get("ok"):
            raise RuntimeError(f"OpenPI server health check failed: {metadata}")
        self.state_dim = int(metadata.get("state_dim", 0))
        actual = (self.state_dim, metadata.get("action_dim"))
        if self.state_dim not in SUPPORTED_STATE_DIMS or actual[1] != ACTION_DIM:
            raise RuntimeError(
                f"OpenPI server contract is {actual}, expected state in "
                f"{SUPPORTED_STATE_DIMS} and {ACTION_DIM}D action"
            )
        # 41D = joints29 + hands12.  48D additionally prefixes the body
        # state with root_xyz3 + episode-relative IMU quaternion4.
        self.state_dims = {
            "joint_position": 36 if self.state_dim == 48 else 29,
            "hand_state": 12,
        }
        server_horizon = int(metadata.get("action_horizon", 0))
        if server_horizon < self.max_action_steps:
            raise RuntimeError(
                f"Server horizon {server_horizon} is shorter than requested {self.max_action_steps}"
            )
        if int(metadata.get("max_token_len", 0)) != MAX_TOKEN_LEN:
            raise RuntimeError(
                f"OpenPI server max_token_len={metadata.get('max_token_len')}, "
                f"expected {MAX_TOKEN_LEN}"
            )
        if metadata.get("discrete_state_input") is not True:
            raise RuntimeError("OpenPI server must use discrete_state_input=True")
        expected_cameras = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
        if tuple(metadata.get("camera_keys", ())) != expected_cameras:
            raise RuntimeError(
                f"OpenPI server camera contract is {metadata.get('camera_keys')}, "
                f"expected {expected_cameras}"
            )
        LOGGER.info("OpenPI pi0.5 RPC connected: %s metadata=%s", self.endpoint, metadata)

    def _connect(self) -> None:
        if self._socket is not None:
            self._socket.close(linger=0)
        socket = self._context.socket(zmq.REQ)
        socket.setsockopt(zmq.LINGER, 0)
        socket.setsockopt(zmq.SNDTIMEO, self.timeout_ms)
        socket.setsockopt(zmq.RCVTIMEO, self.timeout_ms)
        socket.connect(self.endpoint)
        self._socket = socket

    def _rpc(self, request: dict[str, Any]) -> dict[str, Any]:
        assert self._socket is not None
        try:
            self._socket.send(packb(request))
            response = unpackb(self._socket.recv())
        except zmq.Again as exc:
            self._connect()
            raise TimeoutError(f"OpenPI server timed out at {self.endpoint}") from exc
        except zmq.ZMQError:
            self._connect()
            raise
        if not isinstance(response, dict):
            raise RuntimeError(f"Invalid OpenPI RPC response type: {type(response)!r}")
        if response.get("error"):
            raise RuntimeError(f"OpenPI server inference failed:\n{response['error']}")
        return response

    def reset(self) -> None:
        self.last_rtc_used = False
        try:
            self._rpc({"op": "reset"})
        except Exception as exc:
            LOGGER.warning("OpenPI server reset failed: %s", exc)

    def predict_chunk(self, observation: dict, **_: Any) -> np.ndarray:
        head = np.asarray(observation["video"]["head"], dtype=np.uint8)
        wrist = np.asarray(observation["video"]["wrist"], dtype=np.uint8)
        if head.ndim != 3 or wrist.ndim != 3 or head.shape[-1] != 3 or wrist.shape[-1] != 3:
            raise ValueError(f"Expected HxWx3 head/wrist images, got {head.shape}/{wrist.shape}")
        if head.shape[0] != wrist.shape[0]:
            raise ValueError(f"Head/wrist heights differ: {head.shape}/{wrist.shape}")
        if head.shape[1] % 2 or wrist.shape[1] % 2:
            raise ValueError(f"Head/wrist widths must be even, got {head.shape}/{wrist.shape}")
        head_width = head.shape[1] // 2
        wrist_width = wrist.shape[1] // 2
        # Training uses camera 1, 3 and 4 from the original four-camera
        # panorama. ego-right (the second half of head) is intentionally not
        # sent to the model.
        camera_images = {
            "base_0_rgb": np.ascontiguousarray(head[:, :head_width]),
            "left_wrist_0_rgb": np.ascontiguousarray(wrist[:, :wrist_width]),
            "right_wrist_0_rgb": np.ascontiguousarray(wrist[:, wrist_width:]),
        }

        joints = np.asarray(observation["state"], dtype=np.float32).reshape(-1)
        hands = np.asarray(observation["hand"], dtype=np.float32).reshape(-1)
        if joints.size < 29 or hands.size < 12:
            raise ValueError(f"Expected body29 + hands12, got {joints.size} + {hands.size}")
        if self.state_dim == 48:
            root_xyz = np.asarray(observation["xyz"], dtype=np.float32).reshape(-1)
            imu_quat = np.asarray(observation["imu"], dtype=np.float64).reshape(-1)
            if root_xyz.size != 3 or imu_quat.size != 4:
                raise ValueError(
                    f"Expected root xyz3 + quaternion4, got {root_xyz.size} + {imu_quat.size}"
                )
            quat_norm = float(np.linalg.norm(imu_quat))
            if quat_norm < 1e-6:
                raise ValueError("Observed IMU quaternion is degenerate")
            imu_quat = (imu_quat / quat_norm).astype(np.float32)
            body_state = np.concatenate([root_xyz, imu_quat, joints[:29]])
        else:
            body_state = joints[:29]
        state = np.ascontiguousarray(
            np.concatenate([body_state, hands[:12]]), dtype=np.float32
        )
        if state.shape != (self.state_dim,):
            raise RuntimeError(f"Built state {state.shape}, expected {(self.state_dim,)}")
        prompt = str(observation["lang"]).strip()
        if not prompt:
            raise ValueError("OpenPI pi0.5 requires a non-empty language prompt")

        response = self._rpc(
            {
                "op": "infer",
                "observation": {
                    **camera_images,
                    "states": state,
                    "prompt": prompt,
                },
            }
        )
        actions = np.asarray(response.get("actions"), dtype=np.float64)
        if actions.ndim != 2 or actions.shape[1] != ACTION_DIM:
            raise RuntimeError(f"Expected OpenPI action (T,{ACTION_DIM}), got {actions.shape}")
        if not np.all(np.isfinite(actions)):
            raise RuntimeError("OpenPI returned NaN/Inf actions")
        self._prediction_count += 1
        if self._prediction_count == 1 or self._prediction_count % 10 == 0:
            deployed = actions[: self.max_action_steps]
            body_step_mae = (
                float(np.mean(np.abs(np.diff(deployed[:, :82], axis=0))))
                if len(deployed) > 1
                else 0.0
            )
            body_span_mae = (
                float(np.mean(np.abs(deployed[-1, :82] - deployed[0, :82])))
                if len(deployed) > 1
                else 0.0
            )
            left_hand = deployed[:, 82:88]
            right_hand = deployed[:, 88:94]
            grasp_dims = [0, 2, 3, 4, 5]
            LOGGER.info(
                "[OpenPIAction] chunk=%d body_step_mae=%.5f body_span_mae=%.5f "
                "left=[%.3f,%.3f] close=%.0f%% right=[%.3f,%.3f] close=%.0f%%",
                self._prediction_count,
                body_step_mae,
                body_span_mae,
                float(left_hand.min()),
                float(left_hand.max()),
                100.0 * float(np.mean(left_hand[:, grasp_dims] > 0.5)),
                float(right_hand.min()),
                float(right_hand.max()),
                100.0 * float(np.mean(right_hand[:, grasp_dims] > 0.5)),
            )
        self.last_rtc_used = False
        return actions[: self.max_action_steps]

    def close(self) -> None:
        if self._socket is not None:
            self._socket.close(linger=0)
            self._socket = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
