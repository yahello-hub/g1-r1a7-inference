from pathlib import Path
import logging

logger_mp = logging.getLogger(__name__)

def resolve_policy_path(policy_path: str) -> str:
    """Accept either a pretrained_model dir or its parent checkpoint dir."""
    path = Path(policy_path)
    if not path.is_dir():
        return policy_path

    if (path / "config.json").exists():
        return str(path)

    nested_pretrained = path / "pretrained_model"
    if (nested_pretrained / "config.json").exists():
        logger_mp.info(
            "Resolved policy path from checkpoint dir to pretrained_model: %s",
            nested_pretrained,
        )
        return str(nested_pretrained)

    return policy_path
