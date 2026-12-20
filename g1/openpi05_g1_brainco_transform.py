#!/usr/bin/env python3
"""OpenPI input transform matching the G1 BrainCo training camera contract."""

from __future__ import annotations

import dataclasses

import numpy as np


CAMERA_KEYS = (
    "base_0_rgb",
    "left_wrist_0_rgb",
    "right_wrist_0_rgb",
)


def _parse_rgb(image, name: str) -> np.ndarray:
    image = np.asarray(image)
    if image.ndim != 3:
        raise ValueError(f"{name} must be a 3D image, got {image.shape}")
    if image.shape[0] == 3 and image.shape[-1] != 3:
        image = np.transpose(image, (1, 2, 0))
    if image.shape[-1] != 3:
        raise ValueError(f"{name} must be HxWx3 or 3xHxW, got {image.shape}")
    if np.issubdtype(image.dtype, np.floating):
        scale = 255.0 if image.size and float(np.nanmax(image)) <= 1.0 else 1.0
        image = np.clip(image * scale, 0.0, 255.0).astype(np.uint8)
    else:
        image = image.astype(np.uint8, copy=False)
    return np.ascontiguousarray(image)


def split_training_panoramic(image) -> dict[str, np.ndarray]:
    """Select cameras 1, 3 and 4 from [ego-L, ego-R, wrist-L, wrist-R]."""
    panoramic = _parse_rgb(image, "observation/image")
    width = panoramic.shape[1]
    if width % 4:
        raise ValueError(f"Panoramic image width must be divisible by 4, got {width}")
    camera_width = width // 4
    return {
        "base_0_rgb": np.ascontiguousarray(panoramic[:, 0:camera_width]),
        "left_wrist_0_rgb": np.ascontiguousarray(panoramic[:, 2 * camera_width : 3 * camera_width]),
        "right_wrist_0_rgb": np.ascontiguousarray(panoramic[:, 3 * camera_width : 4 * camera_width]),
    }


@dataclasses.dataclass(frozen=True)
class G1BraincoInputs:
    """Map deployment observations to the exact three-image OpenPI input."""

    state_dim: int = 41

    def __call__(self, data: dict) -> dict:
        if all(key in data for key in CAMERA_KEYS):
            images = {key: _parse_rgb(data[key], key) for key in CAMERA_KEYS}
        elif "observation/image" in data:
            # Compatibility path for offline datasets that expose one 4-camera
            # panoramic image. Camera 2 (ego-right) is intentionally discarded.
            images = split_training_panoramic(data["observation/image"])
        else:
            raise KeyError(
                "Expected direct base_0_rgb/left_wrist_0_rgb/right_wrist_0_rgb "
                "images or observation/image panoramic input"
            )

        state = np.asarray(data["states"], dtype=np.float32).reshape(-1)
        if state.shape != (self.state_dim,):
            raise ValueError(
                f"Expected {self.state_dim}D G1 BrainCo state, got {state.shape}"
            )

        result = {
            "state": state,
            "image": images,
            "image_mask": {key: np.True_ for key in CAMERA_KEYS},
        }
        if "actions" in data:
            result["actions"] = np.asarray(data["actions"], dtype=np.float32)
        if "prompt" in data:
            prompt = str(data["prompt"])
            result["prompt"] = " ".join(
                token.lower() for token in prompt.split("/")[-1].split("_")
            )
        return result
