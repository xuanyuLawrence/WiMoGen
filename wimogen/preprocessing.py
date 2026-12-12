"""Shared Butterworth state filtering and temporal Savitzky-Golay pose filtering."""

import json
from pathlib import Path
import numpy as np
from scipy.signal import butter, filtfilt, savgol_filter


def smooth_signals(rssi, phase, distance, rp, ip, method="butter", **kwargs):
    def filt(value):
        x = np.asarray(value, dtype=float)
        if method == "butter":
            b, a = butter(
                kwargs.get("order", 4), kwargs.get("cutoff", 0.05), btype="low"
            )
            return filtfilt(b, a, x)
        if method == "savgol":
            window = min(kwargs.get("window", 7), len(x) if len(x) % 2 else len(x) - 1)
            return (
                x.copy()
                if window < 3
                else savgol_filter(x, window, min(kwargs.get("poly", 3), window - 1))
            )
        if method == "mean":
            k = min(len(x), kwargs.get("k", 5))
            return np.convolve(x, np.ones(k) / k, mode="same")
        raise ValueError(f"Unsupported filter: {method}")

    return tuple(filt(x) for x in (rssi, phase, distance, rp, ip))


def load_pose_trajectory(root, samples, use_filter=True):
    poses, keys = [], []
    for sid in samples:
        with (Path(root) / "json" / (Path(sid).stem + ".json")).open(
            encoding="utf8"
        ) as f:
            data = json.load(f)
        poses.append(data["instruction"])
        meta = data.get("meta", {})
        # Respect explicit sequence/session metadata when the prepared data supplies it.
        keys.append(
            tuple(
                meta.get(k)
                for k in (
                    "scene_id",
                    "subject_id",
                    "session_id",
                    "sequence_id",
                    "source",
                )
            )
        )
    poses = np.asarray(poses, dtype=np.float64)
    if not use_filter:
        return poses.astype(np.float32)
    start = 0
    for end in range(1, len(poses) + 1):
        if end == len(poses) or keys[end] != keys[start]:
            count = end - start
            window = min(7, count if count % 2 else count - 1)
            if window >= 3:
                poses[start:end] = savgol_filter(
                    poses[start:end], window, min(3, window - 1), axis=0
                )
            start = end
    return poses.astype(np.float32)
