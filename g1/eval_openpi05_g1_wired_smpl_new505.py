#!/usr/bin/env python3
"""Wired OpenPI pi0.5 deployment for G1 FSM 505 and BrainCo hands.

Data path:
  robot rt/lowstate + image_server:5555 -> this DDS client
  -> local OpenPI RPC server -> 50x94D action chunk
  -> FSM 505 body82 + BrainCo hand12

The policy server is local only.  No wireless bridge or robot-side policy
server is involved.
"""

from __future__ import annotations

import argparse

import numpy as np

from smpl_runtime import EvalSystemSMPL, set_inference_seed
from openpi05_smpl_new505_policy import (
    ACTION_HORIZON,
    DEFAULT_ASSET_ID,
    DEFAULT_CHECKPOINT,
    DEFAULT_LANG,
    OpenPi05RemoteSmplPolicy,
    inspect_checkpoint_contract,
)
from view_robot_camera import CameraViewerProcess


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="OpenPI pi0.5 41D/48D -> 94D SMPL deployment over direct wired DDS"
    )
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--checkpoint-step", default="latest")
    parser.add_argument("--asset-id", default=DEFAULT_ASSET_ID)
    parser.add_argument("--policy-host", default="127.0.0.1")
    parser.add_argument("--policy-port", default=8014, type=int)
    parser.add_argument("--policy-timeout", default=120.0, type=float)
    parser.add_argument("--net", default="enp131s0", help="Wired DDS network interface")
    parser.add_argument("--server", default="192.168.123.164", help="Robot image-server IP")
    parser.add_argument("--port", default=5555, type=int, help="Robot image-server port")
    parser.add_argument(
        "--eef",
        default="brainco_hand",
        choices=["brainco_hand", "none"],
    )
    parser.add_argument("--lang", default=DEFAULT_LANG)
    parser.add_argument("--freq", default=30.0, type=float)
    parser.add_argument("--max-action-steps", default=ACTION_HORIZON, type=int)
    parser.add_argument("--replan-threshold", default=32, type=int)
    parser.add_argument("--chunk-blend-frames", default=10, type=int)
    parser.add_argument(
        "--denoising-steps",
        default=10,
        type=int,
        help="Expected server denoising steps (the one-click launcher forwards this to the server)",
    )
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--no-latency-compensation", action="store_true")

    inference_mode = parser.add_mutually_exclusive_group()
    inference_mode.add_argument("--async-inference", dest="async_inference", action="store_true")
    inference_mode.add_argument("--sync-inference", dest="async_inference", action="store_false")
    parser.set_defaults(async_inference=True)

    parser.add_argument("--sensor-timeout", default=0.5, type=float)
    parser.add_argument("--max-publish-seconds", default=0.0, type=float)
    parser.add_argument("--root-mode", choices=["filtered", "lock", "policy"], default="filtered")
    parser.add_argument("--pelvis-ema-prev", default=0.88, type=float)
    parser.add_argument("--torso-ema-prev", default=0.70, type=float)
    parser.add_argument("--root-ema-prev", default=0.80, type=float)
    parser.add_argument("--arm-ema-prev", default=0.78, type=float)
    parser.add_argument("--leg-ema-prev", default=0.82, type=float)
    parser.add_argument("--wrist-ema-prev", default=0.75, type=float)
    parser.add_argument("--max-joint-step", default=0.03, type=float)
    parser.add_argument("--max-wrist-step", default=0.08, type=float)
    parser.add_argument("--max-root-step", default=0.008, type=float)
    parser.add_argument("--max-root-rot-deg", default=1.5, type=float)
    parser.add_argument("--max-hand-step", default=0.05, type=float)
    parser.add_argument("--rerun", action="store_true")
    parser.add_argument("--rerun-memory-limit", default="400MB")
    camera_mode = parser.add_mutually_exclusive_group()
    camera_mode.add_argument("--show-camera", dest="show_camera", action="store_true")
    camera_mode.add_argument("--no-camera", dest="show_camera", action="store_false")
    parser.set_defaults(show_camera=True)
    parser.add_argument("--camera-max-width", default=1600, type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", dest="dry_run", action="store_false", help="Enable robot commands")
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Run live sensing/inference without creating body or hand command writers",
    )
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Read-only DDS/image check; does not connect to or load the policy",
    )
    parser.add_argument(
        "--inspect-checkpoint",
        action="store_true",
        help="Validate Orbax metadata and normalization stats without JAX/model loading",
    )
    parser.add_argument(
        "--model-smoke-test",
        action="store_true",
        help="Request one synthetic model inference; opens no DDS command writers",
    )
    parser.set_defaults(dry_run=True)
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if args.freq <= 0:
        raise SystemExit("--freq must be > 0")
    if not 1 <= args.max_action_steps <= ACTION_HORIZON:
        raise SystemExit(f"--max-action-steps must be in [1,{ACTION_HORIZON}]")
    if not 0 <= args.replan_threshold < args.max_action_steps:
        raise SystemExit("--replan-threshold must be in [0,max-action-steps)")
    if args.async_inference and args.max_action_steps < 32:
        raise SystemExit("Async OpenPI deployment needs at least 32 action steps")
    if args.policy_timeout <= 0:
        raise SystemExit("--policy-timeout must be > 0")
    if args.denoising_steps < 1:
        raise SystemExit("--denoising-steps must be >= 1")


def make_policy(args: argparse.Namespace) -> OpenPi05RemoteSmplPolicy:
    return OpenPi05RemoteSmplPolicy(
        host=args.policy_host,
        port=args.policy_port,
        timeout_seconds=args.policy_timeout,
        max_action_steps=args.max_action_steps,
    )


def run_model_smoke_test(args: argparse.Namespace) -> None:
    policy = make_policy(args)
    try:
        observation = {
            "video": {
                "head": np.zeros((480, 1280, 3), dtype=np.uint8),
                "wrist": np.zeros((480, 1280, 3), dtype=np.uint8),
            },
            "state": np.zeros(29, dtype=np.float32),
            "hand": np.zeros(12, dtype=np.float32),
            "xyz": np.array([0.0, 0.0, 0.78866148], dtype=np.float32),
            "imu": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            "lang": args.lang,
        }
        chunk = policy.predict_chunk(observation)
        print(f"[OpenPI Smoke] PASS action={chunk.shape} finite={np.all(np.isfinite(chunk))}")
        print(
            "[OpenPI Smoke] first: body=[%.4f,%.4f] quat_norm=%.4f hand=[%.4f,%.4f]"
            % (
                chunk[0, :82].min(),
                chunk[0, :82].max(),
                np.linalg.norm(chunk[0, 72:76]),
                chunk[0, 82:94].min(),
                chunk[0, 82:94].max(),
            )
        )
    finally:
        policy.close()


def main() -> None:
    args = build_parser().parse_args()
    if args.preflight:
        from preflight import run_preflight

        contract = inspect_checkpoint_contract(args.checkpoint, args.checkpoint_step, args.asset_id)
        run_preflight(
            args.net,
            args.server,
            args.port,
            require_odometry=contract["state_dim"] == 48,
        )
        return

    validate_args(args)
    contract = inspect_checkpoint_contract(args.checkpoint, args.checkpoint_step, args.asset_id)
    print(
        "[OpenPI Contract] PASS "
        f"step={contract['step']} pi05={contract['pi05']} "
        f"state={contract['state_dim']}D action={ACTION_HORIZON}x{contract['action_dim']}D "
        f"asset={contract['asset_id']}"
    )
    if args.inspect_checkpoint:
        return
    if not args.lang.strip():
        raise SystemExit("--lang is required")
    set_inference_seed(args.seed)
    if args.model_smoke_test:
        run_model_smoke_test(args)
        return

    policy = make_policy(args)
    viewer = CameraViewerProcess(
        enabled=args.show_camera,
        server=args.server,
        port=args.port,
        title="G1 Robot View - OpenPI pi0.5 (robot keys are in terminal)",
        max_width=args.camera_max_width,
    )
    print(
        "[OpenPI Control] native RTC: unavailable; using async receding-horizon "
        "buffer with chunk crossfade"
    )
    try:
        with viewer:
            EvalSystemSMPL(
                model_path=args.checkpoint,
                server_address=args.server,
                image_port=args.port,
                frequency=args.freq,
                replan_threshold=args.replan_threshold,
                chunk_blend_frames=args.chunk_blend_frames,
                max_action_steps=args.max_action_steps,
                denoising_steps=args.denoising_steps,
                device="remote-openpi",
                lang_instruction=args.lang,
                latency_compensation=not args.no_latency_compensation,
                enable_rerun=args.rerun,
                rerun_memory_limit=args.rerun_memory_limit,
                dry_run=args.dry_run,
                async_inference=args.async_inference,
                direct_dds=True,
                network_interface=args.net,
                eef_type=args.eef,
                sensor_timeout=args.sensor_timeout,
                max_publish_seconds=args.max_publish_seconds,
                root_mode=args.root_mode,
                pelvis_ema_prev=args.pelvis_ema_prev,
                torso_ema_prev=args.torso_ema_prev,
                root_ema_prev=args.root_ema_prev,
                arm_ema_prev=args.arm_ema_prev,
                leg_ema_prev=args.leg_ema_prev,
                wrist_ema_prev=args.wrist_ema_prev,
                max_joint_step=args.max_joint_step,
                max_wrist_step=args.max_wrist_step,
                max_root_step=args.max_root_step,
                max_root_rot_deg=args.max_root_rot_deg,
                max_hand_step=args.max_hand_step,
                enable_rtc=False,
                policy=policy,
                backend_name="OpenPI pi0.5",
            ).run()
    finally:
        policy.close()


if __name__ == "__main__":
    main()
