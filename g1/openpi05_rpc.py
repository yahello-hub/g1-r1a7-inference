#!/usr/bin/env python3
"""Small msgpack/NumPy codec shared by the local OpenPI server and client."""

from __future__ import annotations

import msgpack
import numpy as np


def _pack_numpy(value):
    if isinstance(value, np.ndarray):
        if value.dtype.kind in ("V", "O", "c"):
            raise ValueError(f"Unsupported NumPy dtype: {value.dtype}")
        array = np.ascontiguousarray(value)
        return {
            b"__ndarray__": True,
            b"data": array.tobytes(),
            b"dtype": array.dtype.str,
            b"shape": array.shape,
        }
    if isinstance(value, np.generic):
        return {
            b"__npgeneric__": True,
            b"data": value.item(),
            b"dtype": value.dtype.str,
        }
    raise TypeError(f"Cannot msgpack value of type {type(value)!r}")


def _unpack_numpy(value):
    if b"__ndarray__" in value:
        return np.ndarray(
            buffer=value[b"data"],
            dtype=np.dtype(value[b"dtype"]),
            shape=tuple(value[b"shape"]),
        ).copy()
    if b"__npgeneric__" in value:
        return np.dtype(value[b"dtype"]).type(value[b"data"])
    return value


def packb(value) -> bytes:
    return msgpack.packb(value, default=_pack_numpy, use_bin_type=True)


def unpackb(payload: bytes):
    return msgpack.unpackb(payload, object_hook=_unpack_numpy, raw=False)
