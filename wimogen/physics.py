"""Pose kinematics used to expose Doppler-relevant motion to the model."""
from __future__ import annotations

import torch
import torch.nn.functional as F

POSE_PHYSICS_DIM = 15


def _vector_quaternion(v: torch.Tensor) -> torch.Tensor:
    """Shortest-arc quaternion rotating +x onto each vector ``v``."""
    unit = F.normalize(v, dim=-1, eps=1e-6)
    x_axis = torch.zeros_like(unit)
    x_axis[..., 0] = 1.0
    xyz = torch.cross(x_axis, unit, dim=-1)
    w = 1.0 + unit[..., 0:1]
    q = torch.cat((w, xyz), dim=-1)
    # Opposite vectors have an undefined cross product; choose the y axis.
    opposite = w.abs() < 1e-5
    fallback = torch.zeros_like(q)
    fallback[..., 2] = 1.0
    q = torch.where(opposite.expand_as(q), fallback, q)
    return F.normalize(q, dim=-1, eps=1e-6)


def pose_motion_features(previous, current, following, dt: float = 1.0) -> torch.Tensor:
    """Return per-joint quaternion, velocity, acceleration and motion state.

    Output is ``[joints, 15]``: quaternion(4), velocity(3), acceleration(3),
    speed, acceleration magnitude, and soft static/moving/accelerating state(3).
    Central differences reduce noise and align motion with Doppler frequency.
    """
    prev = torch.as_tensor(previous, dtype=torch.float32)
    cur = torch.as_tensor(current, dtype=torch.float32)
    nxt = torch.as_tensor(following, dtype=torch.float32)
    if prev.shape != cur.shape or nxt.shape != cur.shape or cur.ndim != 2 or cur.shape[-1] != 3:
        raise ValueError("poses must have the same [joints, 3] shape")
    velocity = (nxt - prev) / max(2.0 * dt, 1e-6)
    acceleration = (nxt - 2.0 * cur + prev) / max(dt * dt, 1e-6)
    root = cur[:1]
    quaternion = _vector_quaternion(cur - root)
    speed = velocity.norm(dim=-1, keepdim=True)
    accel_mag = acceleration.norm(dim=-1, keepdim=True)
    # Scale-free soft states; no dataset-specific hard threshold is required.
    motion_score = speed / (speed.mean().detach() + 1e-6)
    accel_score = accel_mag / (accel_mag.mean().detach() + 1e-6)
    logits = torch.cat((1.0 - motion_score, motion_score, accel_score), dim=-1)
    motion_state = torch.softmax(logits, dim=-1)
    return torch.cat((quaternion, velocity, acceleration, speed, accel_mag, motion_state), dim=-1)


def electromagnetic_regularization(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Preserve complex amplitude, phase motion and Doppler spectrum."""
    pred_amp = torch.sqrt(pred[:, 0].square() + pred[:, 1].square() + 1e-6)
    target_amp = torch.sqrt(target[:, 0].square() + target[:, 1].square() + 1e-6)
    amp_loss = F.smooth_l1_loss(pred_amp, target_amp)
    time_loss = F.smooth_l1_loss(pred[:, :, 1:] - pred[:, :, :-1], target[:, :, 1:] - target[:, :, :-1])
    freq_loss = F.smooth_l1_loss(pred[..., 1:] - pred[..., :-1], target[..., 1:] - target[..., :-1])
    pred_complex = torch.complex(pred[:, 0].float(), pred[:, 1].float())
    target_complex = torch.complex(target[:, 0].float(), target[:, 1].float())
    pred_phase_delta = torch.angle(pred_complex[:, 1:] * pred_complex[:, :-1].conj())
    target_phase_delta = torch.angle(target_complex[:, 1:] * target_complex[:, :-1].conj())
    phase_doppler_loss = F.smooth_l1_loss(pred_phase_delta, target_phase_delta)
    pred_doppler_spectrum = torch.fft.rfft(pred_phase_delta, dim=1).abs()
    target_doppler_spectrum = torch.fft.rfft(target_phase_delta, dim=1).abs()
    doppler_spectrum_loss = F.smooth_l1_loss(pred_doppler_spectrum, target_doppler_spectrum)
    return (amp_loss + 0.5 * time_loss + 0.25 * freq_loss
            + 0.25 * phase_doppler_loss + 0.10 * doppler_spectrum_loss)
