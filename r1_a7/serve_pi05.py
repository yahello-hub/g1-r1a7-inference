"""Local WebSocket server for 16D R1-A7 Dex1 checkpoints."""
import argparse
import logging
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--asset-id", default="local/black_label_up_r1a7")
    parser.add_argument("--port", type=int, default=8016)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    from openpi import transforms
    from openpi.models.pi0_config import Pi0Config
    from openpi.policies.policy_config import create_trained_policy
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer
    from openpi.training import config
    from r1a7_policy import R1A7Inputs, R1A7Outputs

    cfg = config.TrainConfig(
        name="pi05_r1a7_16d_lora",
        exp_name="inference",
        model=Pi0Config(
            pi05=True, action_dim=32, action_horizon=24, discrete_state_input=True,
            paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora",
        ),
        data=config.SimpleDataConfig(
            repo_id=args.asset_id,
            assets=config.AssetsConfig(asset_id=args.asset_id),
            base_config=config.DataConfig(prompt_from_task=True),
            data_transforms=lambda _: transforms.Group(inputs=[R1A7Inputs()], outputs=[R1A7Outputs()]),
        ),
        policy_metadata={"state_dim": 16, "action_dim": 16, "action_horizon": 24},
    )
    policy = create_trained_policy(cfg, args.checkpoint.resolve())
    WebsocketPolicyServer(policy=policy, host="127.0.0.1", port=args.port,
                          metadata=policy.metadata).serve_forever()


if __name__ == "__main__":
    main()
