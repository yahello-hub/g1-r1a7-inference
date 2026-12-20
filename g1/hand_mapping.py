"""BrainCo mapping used by the G1 OpenPI client."""
import numpy as np


def make_hand_map(eef_type):
    if eef_type == "none":
        return np.asarray
    if eef_type != "brainco_hand":
        raise ValueError(f"Unsupported hand: {eef_type}")

    def map_brainco(hand12):
        hands = np.asarray(hand12, dtype=np.float64).reshape(2, 6)
        targets = np.clip(hands[:, [2, 1, 2, 2, 2, 2]], 0.0, 1.0)
        targets[:, 1] = 1.0
        return targets.ravel()

    return map_brainco
