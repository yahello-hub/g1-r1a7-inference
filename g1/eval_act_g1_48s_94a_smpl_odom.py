#!/usr/bin/env python3
"""ACT 48D deployment adapter using odometry-relative root position."""

from __future__ import annotations

import argparse
import logging
import threading
import time

import numpy as np

import eval_act_g1_48s_94a_smpl_new505 as adapter


logger = logging.getLogger("act_g1_48s_94a_odom")


class RelativeRootTracker:
    """Transform world odometry into the episode-relative frame used in data."""

    def __init__(self) -> None:
        self._reference_xy: np.ndarray | None = None
        self._reference_yaw: float | None = None
        self._lock = threading.Lock()

    def reset(self, position: np.ndarray, yaw: float) -> None:
        position = np.asarray(position, dtype=np.float64).reshape(3)
        if not np.isfinite(position).all() or not np.isfinite(yaw):
            raise ValueError("odometry reference must be finite")
        with self._lock:
            self._reference_xy = position[:2].copy()
            self._reference_yaw = float(yaw)

    def transform(self, position: np.ndarray, yaw: float) -> np.ndarray:
        position = np.asarray(position, dtype=np.float64).reshape(3)
        if not np.isfinite(position).all() or not np.isfinite(yaw):
            raise ValueError("odometry sample must be finite")
        with self._lock:
            if self._reference_xy is None or self._reference_yaw is None:
                self._reference_xy = position[:2].copy()
                self._reference_yaw = float(yaw)
            delta_x, delta_y = position[:2] - self._reference_xy
            cosine = np.cos(self._reference_yaw)
            sine = np.sin(self._reference_yaw)
            return np.array(
                [
                    cosine * delta_x + sine * delta_y,
                    -sine * delta_x + cosine * delta_y,
                    position[2],
                ],
                dtype=np.float64,
            )


def yaw_from_quat_wxyz(quaternion: np.ndarray) -> float:
    w, x, y, z = adapter.normalize_quat_wxyz(quaternion)
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


class OdomStateReader48(adapter.LiveStateReader48):
    """Combine LowState joints/IMU with episode-relative SportModeState odometry."""

    def __init__(self):
        from unitree_sdk2py.core.channel import ChannelSubscriber
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_

        super().__init__(root_xyz=np.zeros(3, dtype=np.float64))
        self._root_tracker = RelativeRootTracker()
        self._odom_position: np.ndarray | None = None
        self._odom_received_at = 0.0
        self._odom_event = threading.Event()
        self._subscriber_odom = ChannelSubscriber("rt/odommodestate", SportModeState_)
        self._subscriber_odom.Init(self._odom_callback, 10)

    def _odom_callback(self, message) -> None:
        try:
            position = np.array(
                [message.position[0], message.position[1], message.body_height],
                dtype=np.float64,
            )
            if not np.isfinite(position).all() or position[2] <= 0.0:
                return
        except Exception as exc:
            logger.warning("[Odom] rejected malformed message: %s", exc)
            return
        with self._lock:
            self._odom_position = position
            self._odom_received_at = time.monotonic()
        self._odom_event.set()

    def wait_for_data(self, timeout: float = 5.0) -> bool:
        deadline = time.monotonic() + timeout
        if not super().wait_for_data(timeout):
            return False
        return self._odom_event.wait(timeout=max(0.0, deadline - time.monotonic()))

    def reset_reference(self) -> None:
        with self._lock:
            if self._odom_position is None:
                raise RuntimeError("Cannot reset root reference before receiving rt/odommodestate")
            position = self._odom_position.copy()
            yaw = yaw_from_quat_wxyz(self._raw_imu_quat)
            self._root_tracker.reset(position, yaw)
            self._reference_imu_quat[:] = self._raw_imu_quat
            self._relative_imu_quat[:] = [1.0, 0.0, 0.0, 0.0]
        logger.info("Root x/y and IMU yaw references reset for the new episode")

    @property
    def joint_pos(self) -> np.ndarray:
        with self._lock:
            if self._odom_position is None:
                raise RuntimeError("Waiting for rt/odommodestate")
            root_xyz = self._root_tracker.transform(
                self._odom_position,
                yaw_from_quat_wxyz(self._raw_imu_quat),
            )
            return np.concatenate(
                [root_xyz, self._relative_imu_quat, self._joint_pos]
            ).astype(np.float32)

    @property
    def age_s(self) -> float:
        with self._lock:
            lowstate_age = (
                float("inf")
                if self._last_update <= 0.0
                else time.monotonic() - self._last_update
            )
            odom_age = (
                float("inf")
                if self._odom_received_at <= 0.0
                else time.monotonic() - self._odom_received_at
            )
        return max(lowstate_age, odom_age)

    def close(self) -> None:
        self._subscriber_odom.Close()
        self._subscriber.Close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ACT 48D/94D live adapter with odometry-relative root state"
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
    parser.add_argument("--chunk-blend-frames", default=0, type=int)
    parser.add_argument("--splice-overlap-steps", default=15, type=int)
    parser.add_argument("--splice-old-weight", default=0.80, type=float)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-latency-compensation", action="store_true")
    camera_mode = parser.add_mutually_exclusive_group()
    camera_mode.add_argument("--show-camera", dest="show_camera", action="store_true")
    camera_mode.add_argument("--no-camera", dest="show_camera", action="store_false")
    parser.set_defaults(show_camera=True)
    parser.add_argument("--camera-max-width", default=1600, type=int)
    parser.add_argument("--sensor-stale-ms", default=250.0, type=float)
    parser.add_argument("--action-stale-ms", default=750.0, type=float)
    parser.add_argument("--max-action-abs", default=3.0, type=float)
    parser.add_argument("--hand-min", default=-0.25, type=float)
    parser.add_argument("--hand-max", default=1.25, type=float)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", dest="live", action="store_false")
    mode.add_argument("--live", dest="live", action="store_true")
    parser.set_defaults(live=False)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Read-only odometry, LowState, and image check without loading ACT",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint = adapter.verify_checkpoint_contract(args.checkpoint)
    if args.self_test:
        adapter.run_self_test(checkpoint, np.array([0.0, 0.0, 0.78956384]))
        return
    if args.replan_threshold < 0 or args.replan_threshold >= args.max_action_steps:
        raise SystemExit("--replan-threshold must be in [0, --max-action-steps)")
    if args.splice_overlap_steps < 0:
        raise SystemExit("--splice-overlap-steps must be non-negative")
    if not 0.0 <= args.splice_old_weight <= 1.0:
        raise SystemExit("--splice-old-weight must be in [0, 1]")
    if args.sensor_stale_ms <= 0.0 or args.action_stale_ms <= 0.0:
        raise SystemExit("stale timeouts must be positive")

    from unitree_sdk2py.core.channel import ChannelFactoryInitialize

    dry_run = not args.live
    if dry_run and args.eef != "none":
        logger.warning("Dry-run forces --eef none to prevent hand command writers")

    adapter.base.STATE_DIM = adapter.STATE_DIM
    adapter.base.LowStateReader = OdomStateReader48
    adapter.base.ImageStream = adapter.TimestampedImageStream
    adapter.base.build_observation = adapter.build_observation48
    adapter.base.LocalACTPolicy = adapter.LocalACTPolicy48
    adapter.base.RTCActionBuffer = adapter.SpliceActionBuffer
    if dry_run:
        adapter.base.FSMSmplPublisher = adapter.DryRunPublisher
        adapter.base.HandController = adapter.NullHandController

    ChannelFactoryInitialize(0, args.net)
    state_reader = OdomStateReader48()
    try:
        if not state_reader.wait_for_data(5.0):
            raise RuntimeError("Timed out waiting for rt/lowstate and rt/odommodestate")
        state_reader.reset_reference()
        logger.info("Odometry root sample: %s", state_reader.joint_pos[:3].tolist())
        if state_reader.age_s > args.sensor_stale_ms / 1000.0:
            raise RuntimeError("LowState or odometry is stale")
        if args.preflight:
            images = adapter.TimestampedImageStream(args.server, args.port)
            try:
                if not images.wait_for_data(10.0):
                    raise RuntimeError("Timed out waiting for camera images")
                head, wrist = images.get_images()
                observation = adapter.build_observation48(
                    head,
                    wrist,
                    state_reader.joint_pos,
                    np.zeros(adapter.HAND_DIM, dtype=np.float32),
                )
                age = max(state_reader.age_s, images.age_s)
                if age > args.sensor_stale_ms / 1000.0:
                    raise RuntimeError("LowState, odometry, or image stream is stale")
                logger.info(
                    "PREFLIGHT PASS (read-only): image=%s state=%s root_xyz=%s age=%.0fms",
                    observation[adapter.IMAGE_KEY].shape,
                    observation[adapter.STATE_KEY].shape,
                    observation[adapter.STATE_KEY][:3].tolist(),
                    age * 1000.0,
                )
            finally:
                images.shutdown()
            return
    finally:
        state_reader.close()

    viewer = adapter.CameraViewerProcess(
        enabled=args.show_camera,
        server=args.server,
        port=args.port,
        title="G1 Robot View - ACT odometry-relative root",
        max_width=args.camera_max_width,
    )
    with viewer:
        system = adapter.SafeEvalSystem48(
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
        logger.info(
            "%s root source=rt/odommodestate: episode-relative x/y + body_height; "
            "both LowState and odometry must remain fresh",
            "DRY-RUN" if dry_run else "LIVE",
        )
        try:
            system.run()
        finally:
            system.lowstate.close()


if __name__ == "__main__":
    main()
