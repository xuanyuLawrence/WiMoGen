"""Shared cosine DDPM scheduler, epsilon prediction, 1000 ancestral steps."""

import math
import torch


class DiffusionScheduler:
    prediction_type = "epsilon"

    def __init__(self, num_steps=1000, device="cpu"):
        self.device = torch.device(device)
        self.num_steps = num_steps
        t = torch.linspace(0, 1, num_steps + 1, device=self.device)
        abar = torch.cos((t + 0.008) / 1.008 * math.pi * 0.5).square()
        abar = abar / abar[0]
        self.betas = (1 - abar[1:] / abar[:-1]).clamp(1e-6, 0.999)
        self.alphas = 1 - self.betas
        self.alphas_cum = self.alphas.cumprod(0)

    def add_noise(self, x0, t):
        noise = torch.randn_like(x0)
        abar = self.alphas_cum[t].view(-1, 1, 1, 1)
        return abar.sqrt() * x0 + (1 - abar).sqrt() * noise, noise

    def predict_x0(self, x_t, t, eps_pred):
        # Differentiable so auxiliary losses also train the denoiser.
        abar = self.alphas_cum[t].view(-1, 1, 1, 1)
        return (x_t - (1 - abar).sqrt() * eps_pred) / abar.sqrt().clamp_min(1e-8)

    @torch.no_grad()
    def p_sample_step(self, model, x_t, t, img, pose, state, pose_physics=None):
        beta = self.betas[t].view(-1, 1, 1, 1)
        alpha = self.alphas[t].view(-1, 1, 1, 1)
        abar = self.alphas_cum[t].view(-1, 1, 1, 1)
        prev = self.alphas_cum[(t - 1).clamp_min(0)].view(-1, 1, 1, 1)
        prev = torch.where((t == 0).view(-1, 1, 1, 1), torch.ones_like(prev), prev)
        eps = model(x_t, t, img, pose, state, pose_physics)
        mean = (x_t - beta / (1 - abar).sqrt() * eps) / alpha.sqrt()
        variance = beta * (1 - prev) / (1 - abar)
        return mean + variance.clamp_min(0).sqrt() * torch.randn_like(x_t)

    @torch.no_grad()
    def sample(self, model, img, pose, state, shape, steps=None, pose_physics=None):
        steps = self.num_steps if steps is None else steps
        if steps != self.num_steps:
            raise ValueError(
                f"Paper DDPM sampling requires {self.num_steps} steps; got {steps}."
            )
        x = torch.randn(shape, device=self.device)
        for step in range(self.num_steps - 1, -1, -1):
            t = torch.full((shape[0],), step, device=self.device, dtype=torch.long)
            x = self.p_sample_step(model, x, t, img, pose, state, pose_physics)
        return x
