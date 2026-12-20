"""ACT inference for the R1-A7 upper body (arms and Dex1).

The heavy lifting -- asynchronous chunk inference, temporal ensembling, the
DDS bridge, the four-camera subscriber and the Rerun visualizer -- lives in
``unitree_lerobot.eval_robot.r1a7_common``. This file is only the ACT-specific
part: loading a LeRobot checkpoint and running one forward pass.

The policy consumes four 480x640 RGB cameras plus a joint state vector and
emits an action of the same width. 18 of those values are the controlled
joints, laid out exactly like the training dataset:

    [0:7]   left arm   shoulder pitch/roll/yaw, elbow, wrist roll/pitch/yaw
    [7:14]  right arm  same order
    [14:16] left Dex1  finger_joint_1, finger_joint_2   (URDF prismatic metres)
    [16:18] right Dex1 finger_joint_1, finger_joint_2

Some datasets prepend extra channels that stay constant through the whole
recording (``r1a7_8_12_data_73`` is 22D: four zeros, then the 18 above).
``infer_state_layout`` recovers that offset from the dataset metadata, so both
widths run without a flag.

16D motor datasets instead store the same 14 arm angles followed by left/right
Dex1 motor radians (0=closed, 5=open). Their named metadata selects the motor
adapter automatically; observations remain in the original training units.

Two run modes, both driven by the same asynchronous chunk-inference engine so
the timing behaviour you debug offline is the timing you get on hardware:

  --mode real    Closed loop on the robot. Images arrive from the PC2
                 four-camera ZMQ service, state from ``rt/lowstate``, arm
                 commands go out on ``rt/lowcmd`` and grippers to Dex1.

  --mode rerun   Open loop from the training dataset. Observations are replayed
                 from LeRobot frames, and the predicted action drives an
                 A7 URDF rendered in Rerun next to the recorded ground truth.
                 Nothing is published to DDS, so it is safe without a robot.

Examples:

  ./run.sh rerun act    # open-loop replay with the URDF in Rerun
  ./run.sh real  act    # closed loop on the robot
"""

import logging
import sys
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path
from pprint import pformat
from typing import Any

import numpy as np
import torch
from torch import nn

# Put this repository ahead of any other `unitree_lerobot` checkout on sys.path
# before the first `unitree_lerobot.*` import. An editable install of a second
# checkout also claims the package name, and `eval_robot.r1a7_common` only
# exists here. Searching upward for the marker keeps this correct no matter how
# deeply the backend is nested.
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
from lerobot.configs.policies import PreTrainedConfig  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402
from lerobot.policies.factory import make_policy, make_pre_post_processors  # noqa: E402
from lerobot.policies.pretrained import PreTrainedPolicy  # noqa: E402
from lerobot.processor import PolicyAction, PolicyProcessorPipeline  # noqa: E402
from lerobot.processor.rename_processor import rename_stats  # noqa: E402
from lerobot.utils.utils import get_safe_torch_device, init_logging  # noqa: E402

from unitree_lerobot.eval_robot.r1a7_common import (  # noqa: E402
    EngineConfig,
    RobotBridgeConfig,
    VisualizerConfig,
    build_session,
    infer_state_layout,
    resolve_horizon,
    run_evaluation,
)
from unitree_lerobot.eval_robot.utils.utils import resolve_policy_path  # noqa: E402

import logging_mp  # noqa: E402

try:
    logging_mp.basicConfig(level=logging_mp.INFO)
except RuntimeError:
    # Another module already configured logging_mp; that call is one-shot.
    pass
logger_mp = logging_mp.getLogger(__name__)
# basicConfig above is a no-op when logging was configured elsewhere, which
# would otherwise leave this logger at WARNING and hide the whole run.
logger_mp.setLevel(logging_mp.INFO)
# The shared modules log through the stdlib logger; make sure that shows too.
logging.getLogger("unitree_lerobot.eval_robot.r1a7_common").setLevel(logging.INFO)


@dataclass
class EvalR1A7Config:
    """Configuration for R1-A7 upper-body ACT evaluation."""

    repo_id: str = ""
    policy: PreTrainedConfig | None = None

    root: str = ""
    rename_map: dict[str, str] = field(default_factory=dict)

    # real  = closed loop on hardware
    # rerun = open loop replay of dataset observations
    mode: str = "rerun"

    # --- Timing -----------------------------------------------------------
    action_publish_rate: float = 100
    # Upper bound on re-planning; the worker self-limits when it is still busy,
    # so this is "replan as fast as the GPU allows". ACT inference is ~9ms on a
    # 4090, and more frequent re-planning means fresher observations.
    inference_rate: float = 50.0
    chunk_size: int = 0  # 0 => use the policy's own chunk length
    timing_log_interval_s: float = 1.0

    # Every chunk lives on one absolute timeline and overlapping chunks are
    # blended with weight exp(-coeff * age_in_chunk). That is ACT temporal
    # ensembling, and it is what removes the step change at a chunk boundary.
    # Small coeff -> near-uniform average (smoothest). Negative disables
    # blending and falls back to "newest chunk wins".
    action_ensemble_coeff: float = 0.01
    max_live_chunks: int = 16
    # Extra first-order low-pass on the published action. The ensemble above
    # already smooths, so this stays off by default; 1.0 = no smoothing.
    action_smoothing_alpha: float = 1.0

    # --- Real robot -------------------------------------------------------
    net: str = "enp49s0"
    image_host: str = "192.168.123.164"
    image_port: int = 5555
    image_wait_s: float = 10.0
    dry_run: bool = False  # read lowstate, never publish lowcmd
    enable_dex1: bool = True
    max_joint_delta: float = 0.04  # rad per 50 Hz lowcmd write
    control_dt: float = 0.01
    head_pose_file: str = ""
    lock_waist: bool = True
    init_duration_s: float = 3.0
    show_live_images: bool = False

    # --- Open-loop replay -------------------------------------------------
    episode_index: int = 0
    max_steps: int = 0  # 0 => whole episode
    replay_realtime: bool = True

    # --- Visualization ----------------------------------------------------
    visualization: bool = True
    urdf_path: str = ""
    rerun_memory_limit: str = "2GB"
    # Write an .rrd file instead of opening the viewer (handy over SSH).
    rerun_save_path: str = ""
    log_images: bool = True

    def __post_init__(self):
        policy_path = parser.get_path_arg("policy")
        if policy_path:
            policy_path = resolve_policy_path(policy_path)
            cli_overrides = parser.get_cli_overrides("policy")
            self.policy = PreTrainedConfig.from_pretrained(policy_path, cli_overrides=cli_overrides)
            self.policy.pretrained_path = policy_path
        else:
            logging.warning(
                "No pretrained path was provided, evaluated policy will be built from scratch "
                "(random weights)."
            )
        if self.mode not in ("real", "rerun"):
            raise ValueError(f"--mode must be 'real' or 'rerun', got {self.mode!r}")

    @classmethod
    def __get_path_fields__(cls) -> list[str]:
        return ["policy"]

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
        )

    def visualizer_config(self) -> VisualizerConfig:
        return VisualizerConfig(
            urdf_path=self.urdf_path,
            rerun_memory_limit=self.rerun_memory_limit,
            rerun_save_path=self.rerun_save_path,
            log_images=self.log_images,
            application_id="R1A7_eval",
        )


class ACTChunkPredictor:
    """One ACT forward pass -> a (T, D) action chunk."""

    def __init__(
        self,
        policy: PreTrainedPolicy,
        device: torch.device,
        preprocessor: PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
        postprocessor: PolicyProcessorPipeline[PolicyAction, PolicyAction],
        use_amp: bool,
    ):
        self.policy = policy
        self.device = device
        self.preprocessor = preprocessor
        self.postprocessor = postprocessor
        self.use_amp = use_amp

    def __call__(self, observation: dict[str, Any], task: str) -> np.ndarray:
        observation = dict(observation)
        device = self.device
        with (
            torch.inference_mode(),
            torch.autocast(device_type=device.type)
            if device.type == "cuda" and self.use_amp
            else nullcontext(),
        ):
            for name in list(observation):
                value = observation[name]
                if not hasattr(value, "unsqueeze"):
                    continue
                if "images" in name:
                    value = value.type(torch.float32) / 255.0
                    value = value.permute(2, 0, 1).contiguous()
                observation[name] = value.unsqueeze(0).to(device)

            observation["task"] = task or ""
            observation["robot_type"] = ""
            chunk = self.policy.predict_action_chunk(self.preprocessor(observation))
            chunk = self.postprocessor(chunk)
            chunk = chunk.squeeze(0).to("cpu").numpy()
        return np.atleast_2d(chunk)


def eval_policy(
    cfg: EvalR1A7Config,
    dataset: LeRobotDataset,
    policy: PreTrainedPolicy,
    preprocessor: PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    postprocessor: PolicyProcessorPipeline[PolicyAction, PolicyAction],
) -> None:
    assert isinstance(policy, nn.Module), "Policy must be a PyTorch nn module."
    logger_mp.info(f"Arguments: {cfg}")

    session = None
    try:
        # Reject incompatible policy/dataset pairs before starting DDS.
        layout = infer_state_layout(dataset)
        policy_action_dim = int(policy.config.output_features["action"].shape[0])
        policy_state_dim = int(policy.config.input_features["observation.state"].shape[0])
        if policy_action_dim != layout.dim or policy_state_dim != layout.dim:
            raise ValueError(
                f"Policy state/action is {policy_state_dim}D/{policy_action_dim}D but "
                f"dataset {cfg.repo_id!r} is {layout.dim}D. Use its training dataset."
            )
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
            layout=layout,
        )

        policy.reset()
        preprocessor.reset()
        postprocessor.reset()

        device = get_safe_torch_device(policy.config.device)
        predictor = ACTChunkPredictor(
            policy=policy,
            device=device,
            preprocessor=preprocessor,
            postprocessor=postprocessor,
            use_amp=policy.config.use_amp,
        )

        # ACT predicts chunk_size steps but is trained to execute only the
        # first n_action_steps of them, so that is the right default horizon.
        # Running the full 100-step chunk would leave the robot open-loop for
        # over three seconds per inference.
        horizon = resolve_horizon(
            cfg.engine_config(),
            policy_horizon=int(
                getattr(policy.config, "n_action_steps", 0)
                or getattr(policy.config, "chunk_size", 0)
                or 0
            ),
            chunk_capacity=int(getattr(policy.config, "chunk_size", 0) or 0),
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
def eval_main(cfg: EvalR1A7Config):
    logging.info(pformat(asdict(cfg)))
    if cfg.policy is None:
        raise ValueError("--policy.path is required.")

    device = get_safe_torch_device(cfg.policy.device, log=True)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    logging.info("Loading dataset metadata and policy.")
    dataset = (
        LeRobotDataset(repo_id=cfg.repo_id, root=cfg.root)
        if cfg.root
        else LeRobotDataset(repo_id=cfg.repo_id)
    )

    policy = make_policy(cfg=cfg.policy, ds_meta=dataset.meta)
    policy.eval()

    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=cfg.policy,
        pretrained_path=cfg.policy.pretrained_path,
        dataset_stats=rename_stats(dataset.meta.stats, cfg.rename_map),
        preprocessor_overrides={
            "device_processor": {"device": cfg.policy.device},
            "rename_observations_processor": {"rename_map": cfg.rename_map},
        },
    )

    with (
        torch.no_grad(),
        torch.autocast(device_type=device.type) if cfg.policy.use_amp else nullcontext(),
    ):
        eval_policy(cfg, dataset, policy, preprocessor, postprocessor)

    logging.info("End of eval")


if __name__ == "__main__":
    init_logging()
    eval_main()
