"""Observation sources: live four-camera + robot state, or dataset replay.

Both produce the same canonical observation dict, which is what makes one
engine serve every backend:

    {
        "observation.images.cam_left_high":   HWC uint8 tensor,
        "observation.images.cam_right_high":  HWC uint8 tensor,
        "observation.images.cam_left_wrist":  HWC uint8 tensor,
        "observation.images.cam_right_wrist": HWC uint8 tensor,
        "observation.state":                  (D,) float32 tensor,
    }

Backends convert from this into whatever their policy wants (ACT keeps it as
is, PI renames and drops to numpy, ...). ``snapshot`` is called from the
inference worker thread, so implementations must be safe to call concurrently
with the control loop.
"""

import logging
import struct
import threading
import time
from typing import Any

import cv2
import numpy as np
import torch

from unitree_lerobot.eval_robot.r1a7_common.layout import CAMERA_KEYS

logger = logging.getLogger(__name__)


class ObservationSource:
    """Produces the observation dict the policy consumes."""

    task: str = ""

    def snapshot(self) -> tuple[dict[str, Any], np.ndarray] | None:
        raise NotImplementedError

    def close(self) -> None:
        pass


# --------------------------------------------------------------------------
# Live cameras
# --------------------------------------------------------------------------
class FourCameraSubscriber:
    """Receive the PC2 Dex1 four-camera stream and split it into 4 BGR frames.

    Deliberately mirrors ``record/r1_a7_record.py`` so evaluation sees exactly
    the wire format that produced the training data. Reimplemented here rather
    than imported, because importing the recorder would drag in the whole
    Placo/XR teleoperation stack.
    """

    def __init__(self, address: str, port: int):
        import zmq

        self._zmq = zmq
        self.connect = f"tcp://{address}:{int(port)}"
        self.lock = threading.Lock()
        self.frames: tuple[np.ndarray, ...] | None = None
        self.frame_id = 0
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.context = None
        self.socket = None

    def start(self) -> None:
        zmq = self._zmq
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.SUB)
        self.socket.setsockopt(zmq.SUBSCRIBE, b"")
        self.socket.setsockopt(zmq.RCVHWM, 2)
        self.socket.setsockopt(zmq.RCVTIMEO, 500)
        self.socket.connect(self.connect)
        self.thread = threading.Thread(target=self._loop, name="r1a7-four-camera", daemon=True)
        self.thread.start()
        logger.info(f"Image client subscribing to {self.connect}")

    @staticmethod
    def _decode(message: bytes) -> tuple[np.ndarray, ...]:
        header_size = struct.calcsize("II")
        if len(message) < header_size:
            raise ValueError("message is shorter than the Dex1 image header")
        color_size, ir_size = struct.unpack("II", message[:header_size])
        color_end = header_size + color_size
        if color_size <= 0 or color_end > len(message):
            raise ValueError("invalid JPEG size in Dex1 image header")
        if ir_size and color_end + ir_size > len(message):
            raise ValueError("invalid IR size in Dex1 image header")

        combined = cv2.imdecode(
            np.frombuffer(message[header_size:color_end], dtype=np.uint8), cv2.IMREAD_COLOR
        )
        if combined is None:
            raise ValueError("failed to decode PC2 JPEG")
        if combined.shape[1] % 4:
            raise ValueError(
                f"combined image width {combined.shape[1]} cannot be divided into four cameras"
            )
        return tuple(np.hsplit(combined, 4))

    def _loop(self) -> None:
        zmq = self._zmq
        last_error = ""
        while not self.stop_event.is_set():
            try:
                frames = self._decode(self.socket.recv())
            except zmq.Again:
                continue
            except zmq.ZMQError:
                if self.stop_event.is_set():
                    break
                continue
            except Exception as exc:
                if str(exc) != last_error:
                    logger.warning(f"Skipped malformed image frame: {exc}")
                    last_error = str(exc)
                continue
            with self.lock:
                self.frames = frames
                self.frame_id += 1

    def wait_first_frame(self, timeout: float) -> bool:
        deadline = time.monotonic() + max(float(timeout), 0.0)
        while time.monotonic() < deadline:
            with self.lock:
                if self.frames is not None:
                    return True
            time.sleep(0.05)
        with self.lock:
            return self.frames is not None

    def get(self) -> tuple[tuple[np.ndarray, ...] | None, int]:
        with self.lock:
            if self.frames is None:
                return None, self.frame_id
            return tuple(frame.copy() for frame in self.frames), self.frame_id

    def close(self) -> None:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=1.0)
        if self.socket is not None:
            self.socket.close(0)
            self.socket = None
        if self.context is not None:
            self.context.term()
            self.context = None


class RealObservationSource(ObservationSource):
    """Live cameras plus the robot's measured joint state."""

    def __init__(self, subscriber: FourCameraSubscriber, robot: Any, task: str):
        self.subscriber = subscriber
        self.robot = robot
        self.task = task

    def snapshot(self):
        # Read the joint state *before* copying the frames so the state is, if
        # anything, slightly older than the images rather than newer. The policy
        # is sensitive to this pairing: feeding a state that leads the images by
        # 5 control steps moves the predicted action by ~0.06 rad.
        state = self.robot.get_state()
        frames, _frame_id = self.subscriber.get()
        if frames is None:
            return None
        observation: dict[str, Any] = {}
        for key, frame_bgr in zip(CAMERA_KEYS, frames):
            # The recorder JPEG-encoded these BGR frames straight from
            # cv2.imdecode, and the LeRobot converter flipped them to RGB
            # before training. Match that here or the colours are swapped.
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            observation[key] = torch.from_numpy(np.ascontiguousarray(frame_rgb))
        observation["observation.state"] = torch.from_numpy(state).float()
        return observation, state


# --------------------------------------------------------------------------
# Dataset replay
# --------------------------------------------------------------------------
class DatasetObservationSource(ObservationSource):
    """Replay one episode's observations from a LeRobot dataset.

    The control loop advances ``cursor``; the inference worker reads whatever
    frame is current when it starts, which reproduces the real system's
    "observation is already stale by the time the chunk lands" behaviour.
    """

    def __init__(self, dataset: Any, episode_index: int, max_steps: int = 0):
        episodes = dataset.meta.episodes
        total = int(dataset.meta.total_episodes)
        if not 0 <= episode_index < total:
            raise ValueError(f"episode_index {episode_index} outside 0..{total - 1}")

        self.dataset = dataset
        self.from_index = int(episodes["dataset_from_index"][episode_index])
        self.to_index = int(episodes["dataset_to_index"][episode_index])
        length = self.to_index - self.from_index
        self.length = min(length, max_steps) if max_steps > 0 else length

        first = dataset[self.from_index]
        self.task = first.get("task", "") if isinstance(first, dict) else ""
        self._cursor = 0
        self._lock = threading.Lock()

        # Recorded actions for the whole episode, read straight from the
        # parquet columns. Going through dataset[i] instead would decode four
        # videos per step just to read 18 floats.
        rows = dataset.hf_dataset.select_columns("action")[self.from_index : self.to_index]
        self.recorded_actions = np.asarray(rows["action"], dtype=np.float32)
        logger.info(
            f"Replaying episode {episode_index}: {self.length} frames "
            f"(dataset rows {self.from_index}..{self.to_index - 1}), task={self.task!r}"
        )

    @property
    def cursor(self) -> int:
        with self._lock:
            return self._cursor

    def advance(self) -> bool:
        """Step to the next frame; False once the episode is exhausted."""
        with self._lock:
            self._cursor += 1
            return self._cursor < self.length

    def frame(self, index: int) -> dict[str, Any]:
        index = int(np.clip(index, 0, self.length - 1))
        return self.dataset[self.from_index + index]

    def recorded_action(self, index: int) -> np.ndarray:
        index = int(np.clip(index, 0, self.length - 1))
        return self.recorded_actions[index]

    def snapshot(self):
        step = self.frame(self.cursor)
        observation: dict[str, Any] = {}
        for key in CAMERA_KEYS:
            image = step[key]
            # Dataset images are CHW float32 in [0,1]; the canonical dict is
            # HWC uint8, so undo the dataset's normalization.
            image = (image.permute(1, 2, 0) * 255.0).clamp(0, 255).to(torch.uint8)
            observation[key] = image.contiguous()
        state = step["observation.state"].cpu().numpy().astype(np.float32)
        observation["observation.state"] = torch.from_numpy(state).float()
        return observation, state
