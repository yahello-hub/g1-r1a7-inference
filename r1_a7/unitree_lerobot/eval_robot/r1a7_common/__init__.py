"""Shared R1-A7 evaluation runtime.

Everything in here is policy-agnostic: the asynchronous chunk-inference engine,
the temporal-ensembling buffer, the real-robot DDS bridge, the four-camera ZMQ
subscriber, the dataset replay source, and the Rerun visualizer.

A model backend supplies two things and nothing else:

  * an ``ObservationSource`` adapter is *not* needed -- the sources here already
    produce the canonical observation dict (four camera keys + observation.state)
  * a ``ChunkPredictor``: ``(observation, task) -> (T, D) action chunk``

``ACT_eval`` and ``PI_eval`` each implement only the predictor and
their own CLI config. See ``engine.run_evaluation``.
"""

from unitree_lerobot.eval_robot.r1a7_common.layout import (
    ARM_DOF,
    CAMERA_KEYS,
    CAMERA_STREAM_ORDER,
    DEX1_SIM_CLOSE,
    DEX1_SIM_OPEN,
    LEFT_GRIPPER_SLICE,
    RIGHT_GRIPPER_SLICE,
    infer_state_layout,
    load_head_pose,
    open_ratio_to_sim,
    sim_to_closed_ratio,
)
from unitree_lerobot.eval_robot.r1a7_common.buffer import ActionChunkBuffer
from unitree_lerobot.eval_robot.r1a7_common.sources import (
    DatasetObservationSource,
    FourCameraSubscriber,
    ObservationSource,
    RealObservationSource,
)
from unitree_lerobot.eval_robot.r1a7_common.robot import R1A7RealRobot, RobotBridgeConfig
from unitree_lerobot.eval_robot.r1a7_common.visualize import R1A7Visualizer, VisualizerConfig
from unitree_lerobot.eval_robot.r1a7_common.engine import (
    EngineConfig,
    resolve_horizon,
    run_evaluation,
)
from unitree_lerobot.eval_robot.r1a7_common.session import Session, build_session

__all__ = [
    "ARM_DOF",
    "CAMERA_KEYS",
    "CAMERA_STREAM_ORDER",
    "DEX1_SIM_CLOSE",
    "DEX1_SIM_OPEN",
    "LEFT_GRIPPER_SLICE",
    "RIGHT_GRIPPER_SLICE",
    "ActionChunkBuffer",
    "DatasetObservationSource",
    "EngineConfig",
    "FourCameraSubscriber",
    "ObservationSource",
    "R1A7RealRobot",
    "R1A7Visualizer",
    "RealObservationSource",
    "RobotBridgeConfig",
    "Session",
    "VisualizerConfig",
    "build_session",
    "infer_state_layout",
    "load_head_pose",
    "open_ratio_to_sim",
    "resolve_horizon",
    "run_evaluation",
    "sim_to_closed_ratio",
]
