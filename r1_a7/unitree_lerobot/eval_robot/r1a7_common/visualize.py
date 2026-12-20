"""Rerun visualization: camera streams, state/action plots, and the A7 URDF."""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from unitree_lerobot.eval_robot.r1a7_common import paths
from unitree_lerobot.eval_robot.r1a7_common.layout import CAMERA_KEYS
from unitree_lerobot.eval_robot.utils.r1_a7_urdf_rerun import (
    STATE_JOINT_NAMES,
    R1A7RerunRobot,
    R1A7UrdfModel,
    StateLayout,
)

logger = logging.getLogger(__name__)


@dataclass
class VisualizerConfig:
    """The subset of a backend's CLI config the visualizer needs."""

    urdf_path: str = ""
    rerun_memory_limit: str = "2GB"
    # Write an .rrd file instead of opening the viewer (handy over SSH).
    rerun_save_path: str = ""
    log_images: bool = True
    application_id: str = "R1A7_eval"
    # Waist yaw the real robot is being held at, so the rendered URDF matches
    # the hardware. Neither the state nor the action vector carries the waist.
    waist_yaw: float = 0.0


class R1A7Visualizer:
    """Images, state/action plots, and the A7 URDF in a single recording."""

    def __init__(self, cfg: VisualizerConfig, with_ground_truth: bool, layout: StateLayout):
        import rerun as rr
        import rerun.blueprint as rrb

        self.rr = rr
        self.cfg = cfg
        self.with_ground_truth = with_ground_truth
        self.layout = layout
        self.log_images = cfg.log_images

        rr.init(cfg.application_id)
        if cfg.rerun_save_path:
            rr.save(cfg.rerun_save_path)
            logger.info(f"Recording Rerun data to {cfg.rerun_save_path}")
        else:
            rr.spawn(memory_limit=cfg.rerun_memory_limit)

        urdf_path = Path(cfg.urdf_path) if cfg.urdf_path else paths.DEFAULT_URDF_PATH
        self.robot_viz: R1A7RerunRobot | None = None
        self.gt_viz: R1A7RerunRobot | None = None
        try:
            model = R1A7UrdfModel(urdf_path)
            self.robot_viz = R1A7RerunRobot(
                model,
                entity_prefix="world/predicted",
                color_override=(255, 140, 0, 255),
                layout=layout,
            )
            self.robot_viz.log_static()
            if with_ground_truth:
                # A translucent grey twin showing the recorded action, kept
                # clearly distinct from the orange predicted robot above.
                self.gt_viz = R1A7RerunRobot(
                    model,
                    entity_prefix="world/recorded",
                    color_override=(120, 130, 150, 170),
                    layout=layout,
                )
                self.gt_viz.log_static()
            logger.info(f"Loaded A7 URDF for Rerun: {urdf_path}")
        except Exception as exc:
            logger.warning(f"URDF visualization disabled ({urdf_path}): {exc}")

        image_views = [
            rrb.Spatial2DView(origin=f"images/{key.split('.')[-1]}", name=key.split(".")[-1])
            for key in CAMERA_KEYS
        ]
        plot_views = [
            rrb.TimeSeriesView(
                origin="plot/action",
                name="Predicted action",
                plot_legend=rrb.PlotLegend(visible=True),
            ),
            rrb.TimeSeriesView(
                origin="plot/state",
                name="Observed state",
                plot_legend=rrb.PlotLegend(visible=True),
            ),
        ]
        if with_ground_truth:
            plot_views.append(
                rrb.TimeSeriesView(
                    origin="plot/error",
                    name="Predicted - recorded",
                    plot_legend=rrb.PlotLegend(visible=True),
                )
            )
        contents = [rrb.Spatial3DView(origin="world", name="R1-A7")]
        if self.log_images:
            contents.append(rrb.Grid(contents=image_views, name="Cameras"))
        contents.append(rrb.Vertical(contents=plot_views, name="Signals"))
        rr.send_blueprint(rrb.Horizontal(contents=contents))

    def log_step(
        self,
        index: int,
        observation: dict[str, Any] | None,
        state: np.ndarray | None,
        action: np.ndarray,
        ground_truth_action: np.ndarray | None = None,
        scalars: dict[str, float] | None = None,
    ) -> None:
        rr = self.rr
        rr.set_time("frame", sequence=int(index))

        if self.log_images and observation is not None:
            for key in CAMERA_KEYS:
                image = observation.get(key)
                if image is None:
                    continue
                array = image.numpy() if isinstance(image, torch.Tensor) else np.asarray(image)
                if array.ndim == 3 and array.shape[0] in (1, 3):
                    array = np.transpose(array, (1, 2, 0))
                rr.log(f"images/{key.split('.')[-1]}", rr.Image(array))

        # Plot the controlled joints under their real names; a wider dataset
        # vector would otherwise shift every curve onto the wrong label.
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        action_joints = self.layout.joint_values(action)
        for name, value in zip(STATE_JOINT_NAMES, action_joints):
            rr.log(f"plot/action/{name}", rr.Scalars(float(value)))
        if state is not None:
            state_joints = self.layout.joint_values(np.asarray(state, dtype=np.float32))
            for name, value in zip(STATE_JOINT_NAMES, state_joints):
                rr.log(f"plot/state/{name}", rr.Scalars(float(value)))
        if ground_truth_action is not None:
            gt_joints = self.layout.joint_values(
                np.asarray(ground_truth_action, dtype=np.float32)
            )
            error = action_joints - gt_joints
            for name, value in zip(STATE_JOINT_NAMES, error):
                rr.log(f"plot/error/{name}", rr.Scalars(float(value)))
            rr.log("plot/error/l1_mean", rr.Scalars(float(np.mean(np.abs(error)))))
        for name, value in (scalars or {}).items():
            rr.log(f"plot/timing/{name}", rr.Scalars(float(value)))

        waist_yaw = float(self.cfg.waist_yaw)
        if self.robot_viz is not None:
            self.robot_viz.log_state(action, waist_yaw=waist_yaw)
        if self.gt_viz is not None and ground_truth_action is not None:
            self.gt_viz.log_state(ground_truth_action, waist_yaw=waist_yaw)
