"""Shared wiring: build the observation source, robot, and visualizer.

Every backend needs the same setup sequence (dataset metadata -> layout ->
source -> optional hardware -> optional Rerun), so it lives here and the
backends only pass their own config through.
"""

import logging
import threading
from dataclasses import dataclass
from typing import Any

import numpy as np

from unitree_lerobot.eval_robot.r1a7_common.layout import (
    CAMERA_STREAM_ORDER,
    infer_state_layout,
)
from unitree_lerobot.eval_robot.r1a7_common.robot import R1A7RealRobot, RobotBridgeConfig
from unitree_lerobot.eval_robot.r1a7_common.sources import (
    DatasetObservationSource,
    FourCameraSubscriber,
    ObservationSource,
    RealObservationSource,
)
from unitree_lerobot.eval_robot.r1a7_common.visualize import R1A7Visualizer, VisualizerConfig

logger = logging.getLogger(__name__)


@dataclass
class Session:
    """Everything the engine needs, plus the handles to tear down afterwards."""

    layout: Any
    source: ObservationSource
    dataset_source: DatasetObservationSource | None = None
    robot: R1A7RealRobot | None = None
    subscriber: FourCameraSubscriber | None = None
    visualizer: R1A7Visualizer | None = None
    initial_action: np.ndarray | None = None
    stop_event: threading.Event | None = None

    def close(self) -> None:
        if self.robot is not None:
            self.robot.stop()
        if self.subscriber is not None:
            self.subscriber.close()
        if self.source is not None:
            self.source.close()


def build_session(
    dataset: Any,
    mode: str,
    episode_index: int = 0,
    max_steps: int = 0,
    visualization: bool = True,
    viz_config: VisualizerConfig | None = None,
    robot_config: RobotBridgeConfig | None = None,
    image_host: str = "192.168.123.164",
    image_port: int = 5555,
    image_wait_s: float = 10.0,
    layout: Any | None = None,
) -> Session:
    """Wire up the observation source and, in real mode, the hardware.

    ``layout`` overrides the inferred ``StateLayout``. Only the multi-task
    backend passes it: ``infer_state_layout`` refuses a prefix that varies
    across the dataset, and a multi-task tag channel varies *by design* (0.1
    for Blue, 0.2 for Green, ...). That check is still the right default -- it
    is what catches a genuinely unknown layout -- so the multi-task path opts
    out explicitly rather than the check being weakened for everyone.
    """
    layout = infer_state_layout(dataset) if layout is None else layout

    # Validate before touching any hardware. `episode_index` is only used to
    # look up a starting pose, but an out-of-range value used to surface as a
    # bare IndexError *after* the lowcmd bridge and the grippers were already
    # running -- and since the exception escaped before the Session existed,
    # nothing owned those handles to shut them down.
    total_episodes = int(dataset.meta.total_episodes)
    if not 0 <= episode_index < total_episodes:
        raise ValueError(
            f"episode_index {episode_index} is outside 0..{total_episodes - 1} for dataset "
            f"with {total_episodes} episodes. Set EPISODE=N (0..{total_episodes - 1})."
        )

    subscriber: FourCameraSubscriber | None = None
    robot: R1A7RealRobot | None = None
    dataset_source: DatasetObservationSource | None = None
    initial_action: np.ndarray | None = None

    if mode == "real":
        # Read the starting pose before bringing up the robot, so a dataset
        # problem cannot leave hardware energised.
        first_index = int(dataset.meta.episodes["dataset_from_index"][episode_index])
        first_step = dataset[first_index]
        task = first_step.get("task", "")
        initial_action = first_step["action"].cpu().numpy()

        subscriber = FourCameraSubscriber(image_host, image_port)
        subscriber.start()
        if not subscriber.wait_first_frame(image_wait_s):
            subscriber.close()
            raise RuntimeError(
                f"No four-camera frame from {subscriber.connect} within "
                f"{image_wait_s:.1f}s. Check the PC2 image service and the network."
            )
        frames, _ = subscriber.get()
        logger.info(
            "Image stream up: "
            + ", ".join(
                f"{name}={frame.shape}"
                for name, frame in zip(CAMERA_STREAM_ORDER, frames or ())
            )
        )
        try:
            robot = R1A7RealRobot(robot_config or RobotBridgeConfig(), layout)
            source: ObservationSource = RealObservationSource(subscriber, robot, task)
        except BaseException:
            # Anything that fails once the bridge is live must still release it;
            # the caller has no handle on it until this function returns.
            if robot is not None:
                robot.stop()
            subscriber.close()
            raise
    else:
        dataset_source = DatasetObservationSource(dataset, episode_index, max_steps)
        source = dataset_source

    try:
        visualizer = None
        if visualization:
            viz_config = viz_config or VisualizerConfig()
            # The waist is not in the state/action vector, so the URDF would be
            # drawn with a straight waist while the real one is held elsewhere.
            if robot is not None and robot.waist_yaw is not None:
                viz_config.waist_yaw = float(robot.waist_yaw)
            visualizer = R1A7Visualizer(
                viz_config,
                with_ground_truth=(mode == "rerun"),
                layout=layout,
            )
    except BaseException:
        if robot is not None:
            robot.stop()
        if subscriber is not None:
            subscriber.close()
        raise

    return Session(
        layout=layout,
        source=source,
        dataset_source=dataset_source,
        robot=robot,
        subscriber=subscriber,
        visualizer=visualizer,
        initial_action=initial_action,
        stop_event=threading.Event(),
    )
