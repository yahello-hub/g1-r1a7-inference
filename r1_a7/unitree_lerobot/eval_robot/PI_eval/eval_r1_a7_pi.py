"""R1-A7 OpenPI WebSocket client for 16D Dex1 motor policies.

The server consumes left head and both wrist cameras and returns 24 x 16 actions.
"""
import logging
import os
import sys
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from pprint import pformat
from typing import Any

import numpy as np
import torch

# Put this repository ahead of any other `unitree_lerobot` checkout on sys.path
# before the first `unitree_lerobot.*` import. See ACT_eval/eval_r1_a7.py.
_REPO_DIR = next(
    parent
    for parent in Path(__file__).resolve().parents
    if (parent / "unitree_lerobot" / "eval_robot").is_dir()
)
if str(_REPO_DIR) in sys.path:
    sys.path.remove(str(_REPO_DIR))
sys.path.insert(0, str(_REPO_DIR))

# Anchors the rest of sys.path (vendored lerobot, SDK); precedes lerobot imports.
from unitree_lerobot.eval_robot.r1a7_common import paths  # noqa: E402,F401

from lerobot.configs import parser  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402
from lerobot.utils.utils import init_logging  # noqa: E402

from unitree_lerobot.eval_robot.r1a7_common import (  # noqa: E402
    EngineConfig,
    RobotBridgeConfig,
    VisualizerConfig,
    build_session,
    resolve_horizon,
    run_evaluation,
)
from unitree_lerobot.eval_robot.r1a7_common.layout import MotorGripperLayout  # noqa: E402

import logging_mp  # noqa: E402

try:
    logging_mp.basicConfig(level=logging_mp.INFO)
except RuntimeError:
    pass
logger_mp = logging_mp.getLogger(__name__)
logger_mp.setLevel(logging_mp.INFO)
logging.getLogger("unitree_lerobot.eval_robot.r1a7_common").setLevel(logging.INFO)


# openpi_client ships inside the openpi repo and is not installed in the
# teleoperation conda env. Importing it from source keeps this script runnable
# without polluting that env; only msgpack and websockets are needed at runtime.
DEFAULT_OPENPI_CLIENT_SRC = ""

# Wire order expected by R1A7Inputs, aligned with CAMERA_KEYS.
PI_IMAGE_KEYS: tuple[str, ...] = (
    "left_high_image",
    "right_high_image",
    "left_wrist_image",
    "right_wrist_image",
)


@dataclass
class EvalR1A7PiConfig:
    """Configuration for R1-A7 π₀.₅ evaluation."""

    repo_id: str = ""
    root: str = ""
    rename_map: dict[str, str] = field(default_factory=dict)

    mode: str = "rerun"

    # --- Server -----------------------------------------------------------
    policy_host: str = "127.0.0.1"
    policy_port: int = 8000
    api_key: str = ""
    openpi_client_src: str = DEFAULT_OPENPI_CLIENT_SRC
    # Overrides the dataset's own task string when set.
    prompt: str = ""

    # --- Timing -----------------------------------------------------------
    action_publish_rate: float = 30.0
    # π₀.₅ inference is ~95ms warm over the websocket, an order of magnitude
    # slower than ACT, so re-planning at 30Hz is not achievable. 10Hz keeps the
    # worker busy without queueing stale requests; the ensemble covers the gap.
    inference_rate: float = 10.0
    chunk_size: int = 0  # 0 => use the server's own horizon
    timing_log_interval_s: float = 1.0

    action_ensemble_coeff: float = 0.01
    max_live_chunks: int = 16
    action_smoothing_alpha: float = 1.0

    # --- Real robot -------------------------------------------------------
    net: str = "enp49s0"
    image_host: str = "192.168.123.164"
    image_port: int = 5555
    image_wait_s: float = 10.0
    dry_run: bool = False
    enable_dex1: bool = True
    max_joint_delta: float = 0.04
    control_dt: float = 0.02
    head_pose_file: str = ""
    init_duration_s: float = 3.0
    # Hold waist yaw fixed; the policy only controls arms and grippers.
    lock_waist: bool = True
    waist_yaw: float | None = None  # None => hold the startup measurement

    # --- Open-loop replay -------------------------------------------------
    episode_index: int = 0
    max_steps: int = 0
    replay_realtime: bool = True

    # --- Visualization ----------------------------------------------------
    visualization: bool = True
    urdf_path: str = ""
    rerun_memory_limit: str = "2GB"
    rerun_save_path: str = ""
    log_images: bool = True
    show_live_images: bool = False

    def __post_init__(self):
        if self.mode not in ("real", "rerun"):
            raise ValueError(f"--mode must be 'real' or 'rerun', got {self.mode!r}")

    def engine_config(self) -> EngineConfig:
        return EngineConfig(
            mode=self.mode,
            action_publish_rate=self.action_publish_rate,
            inference_rate=self.inference_rate,
            chunk_size=self.chunk_size,
            timing_log_interval_s=self.timing_log_interval_s,
            action_ensemble_coeff=self.action_ensemble_coeff,
            max_live_chunks=self.max_live_chunks,
            action_smoothing_alpha=self.action_smoothing_alpha,
            max_steps=self.max_steps,
            replay_realtime=self.replay_realtime,
            init_duration_s=self.init_duration_s,
            show_live_images=self.show_live_images,
        )

    def robot_config(self) -> RobotBridgeConfig:
        return RobotBridgeConfig(
            net=self.net,
            control_dt=self.control_dt,
            max_joint_delta=self.max_joint_delta,
            dry_run=self.dry_run,
            enable_dex1=self.enable_dex1,
            head_pose_file=self.head_pose_file,
            lock_waist=self.lock_waist,
            waist_yaw=self.waist_yaw,
        )

    def visualizer_config(self) -> VisualizerConfig:
        return VisualizerConfig(
            urdf_path=self.urdf_path,
            rerun_memory_limit=self.rerun_memory_limit,
            rerun_save_path=self.rerun_save_path,
            log_images=self.log_images,
            application_id="R1A7_eval_pi05",
        )


def _to_hwc_uint8(value: Any) -> np.ndarray:
    """Canonical observation images are already HWC uint8; be tolerant anyway."""
    array = value.numpy() if isinstance(value, torch.Tensor) else np.asarray(value)
    if array.ndim == 3 and array.shape[0] in (1, 3) and array.shape[2] not in (1, 3):
        array = np.transpose(array, (1, 2, 0))
    if array.dtype != np.uint8:
        # A float image here means someone changed the source; [0,1] -> [0,255].
        scale = 255.0 if float(np.nanmax(array, initial=0.0)) <= 1.0 else 1.0
        array = np.clip(array * scale, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(array)


def _require_server_listening(host: str, port: int, timeout_s: float = 3.0) -> None:
    """Fail fast, and unambiguously, when no policy server is listening.

    Behind an HTTP/SOCKS proxy a dead local port does not refuse the connection:
    the proxy accepts it and hangs up, so websockets reports
    ``InvalidMessage: did not receive a valid HTTP response`` instead of
    "connection refused". A plain socket probe (proxies never see it) turns that
    into the real diagnosis.
    """
    import socket

    name = host.split("//")[-1].split(":")[0] or "127.0.0.1"
    try:
        with socket.create_connection((name, int(port)), timeout=timeout_s):
            return
    except OSError as exc:
        raise ConnectionRefusedError(
            f"No π₀.₅ policy server is listening on {name}:{port} ({exc}).\n"
            "Start one in the openpi venv (it needs ~1 minute to load the JAX weights):\n"
            "Start the local policy with ./r1_a7/run.sh rerun pi05"
        ) from exc


def _is_local_host(host: str) -> bool:
    """True for a loopback or private-LAN address, i.e. one no proxy should see."""
    import ipaddress

    name = host.split("//")[-1].split(":")[0]
    if name in ("localhost", ""):
        return True
    try:
        address = ipaddress.ip_address(name)
    except ValueError:
        return False
    return address.is_loopback or address.is_private


@contextmanager
def _no_proxy_for_localhost(host: str):
    """Stop an HTTP/SOCKS proxy from swallowing the local websocket connection.

    ``websockets`` >= 14 honours ``ALL_PROXY``/``HTTP_PROXY`` by default, and its
    ``no_proxy`` matching is literal -- it does not understand the CIDR form
    ``127.0.0.0/8`` that Clash-style setups export. So ``ws://127.0.0.1:8000``
    gets dialled *through* the proxy, which accepts the TCP connection and then
    closes it, surfacing as::

        websockets.exceptions.InvalidMessage: did not receive a valid HTTP response

    Clearing the proxy variables for the duration of the handshake is the
    reliable fix; passing ``proxy=None`` would need a newer openpi_client than
    the one vendored here.
    """
    names = (
        "ALL_PROXY", "all_proxy", "HTTP_PROXY", "http_proxy",
        "HTTPS_PROXY", "https_proxy", "WS_PROXY", "ws_proxy",
    )
    if not _is_local_host(host):
        yield
        return
    saved = {name: os.environ.pop(name, None) for name in names}
    if any(value for value in saved.values()):
        logger_mp.info(
            f"Ignoring the system proxy while connecting to {host} "
            f"(cleared {', '.join(n for n, v in saved.items() if v)})."
        )
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is not None:
                os.environ[name] = value


class PiChunkPredictor:
    """One websocket round trip to the openpi server -> a (T, D) action chunk.

    Legacy servers use 18D actions. When the dataset is wider (a constant
    prefix, as in the 22D ACT datasets) the chunk is widened back through the
    layout so the engine's width check and the robot bridge stay consistent.
    """

    def __init__(
        self,
        host: str,
        port: int,
        layout: Any,
        api_key: str = "",
        prompt: str = "",
        client_src: str = DEFAULT_OPENPI_CLIENT_SRC,
    ):
        if client_src and client_src not in sys.path:
            sys.path.insert(0, client_src)
        try:
            from openpi_client import websocket_client_policy
        except ImportError as exc:
            raise ImportError(
                "openpi_client is not importable. It ships with the openpi repo; point "
                f"--openpi_client_src at its src directory (tried {client_src!r}). "
                "It also needs `msgpack` and `websockets` in this environment."
            ) from exc

        self.layout = layout
        self.prompt = prompt
        # openpi_client retries forever with no timeout, so an unreachable port
        # would hang the run with only "Still waiting for server..." to show.
        # Check once up front and say exactly what to start.
        _require_server_listening(host, port)
        logger_mp.info(f"Connecting to the π₀.₅ policy server at {host}:{port} ...")
        with _no_proxy_for_localhost(host):
            self.client = websocket_client_policy.WebsocketClientPolicy(
                host=host, port=port, api_key=api_key or None
            )
        metadata = self.client.get_server_metadata()
        logger_mp.info(f"Connected to the policy server. metadata={metadata}")

    def __call__(self, observation: dict[str, Any], task: str) -> np.ndarray:
        from unitree_lerobot.eval_robot.r1a7_common.layout import CAMERA_KEYS

        request: dict[str, Any] = {}
        for pi_key, camera_key in zip(PI_IMAGE_KEYS, CAMERA_KEYS):
            image = observation.get(camera_key)
            if image is None:
                raise KeyError(f"observation is missing {camera_key!r}")
            request[pi_key] = _to_hwc_uint8(image)

        state = observation["observation.state"]
        state = state.numpy() if isinstance(state, torch.Tensor) else np.asarray(state)
        # Legacy servers use the bare 18 controlled joints; a wider
        # dataset vector carries a constant prefix that must not be sent.
        request["state"] = np.asarray(
            state.reshape(-1) if isinstance(self.layout, MotorGripperLayout)
            else self.layout.joint_values(state.reshape(-1)), dtype=np.float32
        )
        request["prompt"] = self.prompt or task or ""

        result = self.client.infer(request)
        chunk = np.atleast_2d(np.asarray(result["actions"], dtype=np.float32))
        if isinstance(self.layout, MotorGripperLayout):
            if chunk.ndim != 2 or chunk.shape[-1] != 16 or not np.isfinite(chunk).all():
                raise ValueError(f"16D motor policy requires finite (T, 16) actions, got {chunk.shape}.")
            return chunk
        if chunk.shape[-1] != self.layout.dim:
            # Widen 18D server output back to the dataset width, restoring the
            # constant prefix so downstream width checks and slicing hold.
            chunk = np.stack([self.layout.embed(row) for row in chunk]).astype(np.float32)
        return chunk


def eval_policy(cfg: EvalR1A7PiConfig, dataset: LeRobotDataset) -> None:
    logger_mp.info(f"Arguments: {cfg}")

    session = None
    try:
        session = build_session(
            dataset=dataset,
            mode=cfg.mode,
            episode_index=cfg.episode_index,
            max_steps=cfg.max_steps,
            visualization=cfg.visualization,
            viz_config=cfg.visualizer_config(),
            robot_config=cfg.robot_config(),
            image_host=cfg.image_host,
            image_port=cfg.image_port,
            image_wait_s=cfg.image_wait_s,
        )

        predictor = PiChunkPredictor(
            host=cfg.policy_host,
            port=cfg.policy_port,
            layout=session.layout,
            api_key=cfg.api_key,
            prompt=cfg.prompt,
            client_src=cfg.openpi_client_src,
        )

        # The server does not advertise its horizon, so probe it with the first
        # real observation. That request is cheap next to loading the model and
        # it means --chunk_size stays optional.
        probe = session.source.snapshot()
        if probe is None:
            raise RuntimeError("Could not read an observation to probe the policy server.")
        probe_chunk = predictor(probe[0], getattr(session.source, "task", ""))
        server_horizon = int(probe_chunk.shape[0])
        logger_mp.info(
            f"Policy server returns chunks of {probe_chunk.shape} "
            f"(horizon={server_horizon}, dim={probe_chunk.shape[-1]})"
        )

        horizon = resolve_horizon(
            cfg.engine_config(),
            policy_horizon=server_horizon,
            chunk_capacity=server_horizon,
        )

        run_evaluation(
            cfg=cfg.engine_config(),
            source=session.source,
            predictor=predictor,
            layout=session.layout,
            horizon=horizon,
            robot=session.robot,
            visualizer=session.visualizer,
            dataset_source=session.dataset_source,
            stop_event=session.stop_event,
            initial_action=session.initial_action,
        )
    except Exception as exc:
        logger_mp.error(f"Evaluation failed: {exc}", exc_info=True)
        raise
    finally:
        if session is not None:
            if session.stop_event is not None:
                session.stop_event.set()
            session.close()
        logger_mp.info("Shutdown complete.")


@parser.wrap()
def eval_main(cfg: EvalR1A7PiConfig):
    logging.info(pformat(asdict(cfg)))
    logging.info("Loading dataset metadata.")
    dataset = (
        LeRobotDataset(repo_id=cfg.repo_id, root=cfg.root)
        if cfg.root
        else LeRobotDataset(repo_id=cfg.repo_id)
    )
    eval_policy(cfg, dataset)
    logging.info("End of eval")


if __name__ == "__main__":
    init_logging()
    eval_main()
