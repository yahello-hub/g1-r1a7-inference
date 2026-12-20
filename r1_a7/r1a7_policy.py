"""Unitree R1-A7 with 14 arm joints and two Dex1 gripper commands."""

import dataclasses

import numpy as np

from openpi import transforms

STATE_DIM = 16
ACTION_DIM = 16


@dataclasses.dataclass(frozen=True)
class R1A7Inputs(transforms.DataTransformFn):
    def __call__(self, data: dict) -> dict:
        state = np.asarray(data['state'], dtype=np.float32)
        if state.shape[-1] != STATE_DIM:
            raise ValueError(f'Expected {STATE_DIM} state dimensions, got {state.shape}')
        images = {}
        for target, source in (
            ('base_0_rgb', 'left_high_image'),
            ('left_wrist_0_rgb', 'left_wrist_image'),
            ('right_wrist_0_rgb', 'right_wrist_image'),
        ):
            image = np.asarray(data[source])
            if image.ndim != 3:
                raise ValueError(f'Expected a 3D image for {source}, got {image.shape}')
            if image.shape[0] == 3 and image.shape[-1] != 3:
                image = np.transpose(image, (1, 2, 0))
            if np.issubdtype(image.dtype, np.floating):
                image = np.clip(image * 255, 0, 255).astype(np.uint8)
            images[target] = image
        inputs = {'state': state, 'image': images,
                  'image_mask': {key: np.True_ for key in images}}
        if 'actions' in data:
            actions = np.asarray(data['actions'], dtype=np.float32)
            if actions.shape[-1] != ACTION_DIM:
                raise ValueError(f'Expected {ACTION_DIM} action dimensions, got {actions.shape}')
            inputs['actions'] = actions
        if 'prompt' in data:
            inputs['prompt'] = data['prompt']
        return inputs


@dataclasses.dataclass(frozen=True)
class R1A7Outputs(transforms.DataTransformFn):
    def __call__(self, data: dict) -> dict:
        return {'actions': np.asarray(data['actions'][..., :ACTION_DIM])}
