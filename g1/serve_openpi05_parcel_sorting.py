#!/usr/bin/env python3
"""Serve the parcel-sorting OpenPI pi0.5 checkpoint on local ZeroMQ."""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import zmq

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from openpi05_rpc import packb, unpackb
from openpi05_g1_brainco_transform import CAMERA_KEYS, G1BraincoInputs
from openpi05_smpl_new505_policy import (
    ACTION_DIM,
    ACTION_HORIZON,
    DEFAULT_ASSET_ID,
    DEFAULT_CHECKPOINT,
    DEFAULT_LANG,
    MAX_TOKEN_LEN,
    inspect_checkpoint_contract,
)


LOGGER = logging.getLogger("openpi05_server")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Local OpenPI pi0.5 parcel-sorting policy server")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--checkpoint-step", default="latest")
    parser.add_argument("--asset-id", default=DEFAULT_ASSET_ID)
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--port", default=8014, type=int)
    parser.add_argument("--action-horizon", default=ACTION_HORIZON, type=int)
    parser.add_argument("--denoising-steps", default=10, type=int)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--default-prompt", default=DEFAULT_LANG)
    parser.add_argument(
        "--openpi-root",
        default=os.environ.get("OPENPI_ROOT", "openpi"),
    )
    return parser


def create_policy(args: argparse.Namespace, checkpoint: Path, state_dim: int):
    openpi_root = Path(args.openpi_root).expanduser().resolve()
    source_root = openpi_root / "src"
    if not (source_root / "openpi" / "models" / "pi0.py").is_file():
        raise FileNotFoundError(f"OpenPI source tree not found under {source_root}")
    sys.path.insert(0, str(source_root))
    # The original OpenPI checkout registers several training configs at import time and
    # those declarations index both variables even though this runtime config
    # does not use their datasets.
    os.environ.setdefault("PSI_HOME", str(openpi_root))
    os.environ.setdefault("DATA_HOME", str(openpi_root / "data"))

    from openpi import transforms
    from openpi.models import pi0_config
    from openpi.policies import policy_config
    from openpi.training import config as training_config

    model_config = pi0_config.Pi0Config(
        pi05=True,
        action_dim=ACTION_DIM,
        action_horizon=args.action_horizon,
        max_token_len=MAX_TOKEN_LEN,
        discrete_state_input=True,
        paligemma_variant="gemma_2b_lora",
        action_expert_variant="gemma_300m_lora",
    )
    runtime_config = training_config.TrainConfig(
        name="openpi_parcel_sorting_runtime",
        exp_name="inference",
        model=model_config,
        data=training_config.SimpleDataConfig(
            repo_id=args.asset_id,
            assets=training_config.AssetsConfig(asset_id=args.asset_id),
            base_config=training_config.DataConfig(prompt_from_task=True),
            data_transforms=lambda _: transforms.Group(
                inputs=[G1BraincoInputs(state_dim=state_dim)]
            ),
        ),
        policy_metadata={
            "model": "pi0.5",
            "state_dim": state_dim,
            "action_dim": ACTION_DIM,
            "action_horizon": args.action_horizon,
        },
    )
    policy = policy_config.create_trained_policy(
        runtime_config,
        checkpoint,
        sample_kwargs={"num_steps": args.denoising_steps},
        default_prompt=args.default_prompt,
    )
    # create_trained_policy currently defaults to PRNG key 0 and does not
    # expose it as an argument. Set it explicitly so --seed is effective.
    import jax

    policy._rng = jax.random.key(args.seed)
    return policy


def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        force=True,
    )
    if args.action_horizon != ACTION_HORIZON:
        LOGGER.warning(
            "Using action horizon %d instead of the inferred training default %d",
            args.action_horizon,
            ACTION_HORIZON,
        )
    if args.denoising_steps < 1:
        raise SystemExit("--denoising-steps must be >= 1")
    contract = inspect_checkpoint_contract(args.checkpoint, args.checkpoint_step, args.asset_id)
    checkpoint = Path(contract["checkpoint"])
    LOGGER.info(
        "Checkpoint contract OK: step=%d state=%d action=%dx%d asset=%s",
        contract["step"],
        contract["state_dim"],
        args.action_horizon,
        ACTION_DIM,
        args.asset_id,
    )
    LOGGER.info("Loading OpenPI pi0.5 from %s", checkpoint)
    started = time.monotonic()
    state_dim = int(contract["state_dim"])
    policy = create_policy(args, checkpoint, state_dim)
    LOGGER.info("OpenPI pi0.5 loaded in %.1fs", time.monotonic() - started)

    context = zmq.Context.instance()
    socket = context.socket(zmq.REP)
    socket.setsockopt(zmq.LINGER, 0)
    endpoint = f"tcp://{args.bind}:{args.port}"
    socket.bind(endpoint)
    metadata = {
        "ok": True,
        "model": "openpi-pi0.5",
        "checkpoint_step": contract["step"],
        "state_dim": state_dim,
        "action_dim": ACTION_DIM,
        "action_horizon": args.action_horizon,
        "max_token_len": MAX_TOKEN_LEN,
        "discrete_state_input": True,
        "denoising_steps": args.denoising_steps,
        "camera_keys": CAMERA_KEYS,
    }
    LOGGER.info("READY %s", endpoint)

    try:
        while True:
            request = unpackb(socket.recv())
            try:
                operation = request.get("op")
                if operation == "ping":
                    response = metadata
                elif operation == "reset":
                    import jax

                    policy._rng = jax.random.key(args.seed)
                    response = {"ok": True}
                elif operation == "infer":
                    observation = request.get("observation")
                    if not isinstance(observation, dict):
                        raise ValueError("infer request is missing observation")
                    state = np.asarray(observation.get("states"))
                    if state.shape != (state_dim,):
                        raise ValueError(f"Expected states ({state_dim},), got {state.shape}")
                    if all(key in observation for key in CAMERA_KEYS):
                        for key in CAMERA_KEYS:
                            image = np.asarray(observation[key])
                            if image.ndim != 3 or image.shape[-1] != 3:
                                raise ValueError(f"Expected {key} HxWx3 image, got {image.shape}")
                    else:
                        image = np.asarray(observation.get("observation/image"))
                        if image.ndim != 3 or image.shape[-1] != 3:
                            raise ValueError(f"Expected HxWx3 panoramic image, got {image.shape}")
                    infer_started = time.monotonic()
                    result = policy.infer(observation)
                    actions = np.asarray(result["actions"], dtype=np.float32)
                    if actions.shape != (args.action_horizon, ACTION_DIM):
                        raise RuntimeError(
                            f"Model returned {actions.shape}, expected "
                            f"{(args.action_horizon, ACTION_DIM)}"
                        )
                    if not np.all(np.isfinite(actions)):
                        raise RuntimeError("Model returned NaN/Inf actions")
                    response = {
                        "ok": True,
                        "actions": actions,
                        "infer_ms": (time.monotonic() - infer_started) * 1000.0,
                    }
                else:
                    raise ValueError(f"Unknown RPC operation: {operation!r}")
            except Exception:
                response = {"ok": False, "error": traceback.format_exc()}
            socket.send(packb(response))
    except KeyboardInterrupt:
        LOGGER.info("Server stopped")
    finally:
        socket.close(linger=0)


if __name__ == "__main__":
    main()
