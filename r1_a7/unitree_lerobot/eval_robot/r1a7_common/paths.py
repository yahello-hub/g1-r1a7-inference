from pathlib import Path
import sys

# .../xr_teleoperate_r1a7/unitree_lerobot/eval_robot/r1a7_common/paths.py
_THIS = Path(__file__).resolve()
COMMON_DIR = _THIS.parent
EVAL_ROBOT_DIR = COMMON_DIR.parent
UNITREE_LEROBOT_DIR = EVAL_ROBOT_DIR.parent
REPO_DIR = UNITREE_LEROBOT_DIR.parent

LEROBOT_SRC_DIR = UNITREE_LEROBOT_DIR / "lerobot" / "src"
SDK_DIR = REPO_DIR / "unitree_sdk2_python"
ASSETS_DIR = REPO_DIR / "assets"
DEFAULT_URDF_PATH = ASSETS_DIR / "r1_a7" / "A7.urdf"
DEFAULT_HEAD_POSE_PATH = REPO_DIR / "teleop" / "image_server" / "head_pose.json"

for path in (SDK_DIR, LEROBOT_SRC_DIR, REPO_DIR):
    if path.is_dir() and str(path) not in sys.path:
        sys.path.insert(0, str(path))
