"""Conditional flow-matching prior over eight-count dance keyframes.

Training-only code. The page runs the exported ONNX file with onnxruntime-web.
Keep STYLE_NAMES in the order of engine/learned_motion.py.
"""
from __future__ import annotations

import math

import torch
from torch import nn

N_JOINTS = 22
KEYFRAMES = 16
STYLE_NAMES = ("film", "indian", "lyric", "groove", "street", "salsa", "modern")
COND_DIM = len(STYLE_NAMES) + 2
FRAME_DIM = N_JOINTS * 6 + 3



class _ResBlock(nn.Module):
    def __init__(self, hidden: int, embed: int, dilation: int):
        super().__init__()
        self.conv1 = nn.Conv1d(hidden, hidden, 3, padding=dilation, dilation=dilation)
        self.conv2 = nn.Conv1d(hidden, hidden, 3, padding=1)
        self.film = nn.Linear(embed, hidden * 2)
        self.norm1 = nn.GroupNorm(8, hidden)
        self.norm2 = nn.GroupNorm(8, hidden)

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(nn.functional.silu(self.norm1(x)))
        scale, shift = self.film(emb).chunk(2, dim=-1)
        h = self.conv2(nn.functional.silu(self.norm2(h) * (1 + scale[..., None]) + shift[..., None]))
        return x + h


class MotionFlow(nn.Module):
    """Velocity field mapping noise to a motion window, conditioned on style/energy."""

    def __init__(self, hidden: int = 192, dilations: tuple[int, ...] = (1, 2, 4, 8, 1, 2)):
        super().__init__()
        embed = 128
        self.time = nn.Sequential(nn.Linear(4, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU())
        self.cond = nn.Sequential(nn.Linear(COND_DIM, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU())
        self.inp = nn.Conv1d(FRAME_DIM, hidden, 1)
        self.blocks = nn.ModuleList(_ResBlock(hidden, embed, d) for d in dilations)
        self.norm = nn.GroupNorm(8, hidden)
        self.out = nn.Sequential(nn.Conv1d(hidden, hidden, 3, padding=1), nn.SiLU(),
                                 nn.Conv1d(hidden, FRAME_DIM, 1))
        self.register_buffer("x_mean", torch.zeros(1, 1, FRAME_DIM))
        self.register_buffer("x_std", torch.ones(1, 1, FRAME_DIM))

    def set_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.x_mean.copy_(mean.reshape(1, 1, FRAME_DIM))
        self.x_std.copy_(std.reshape(1, 1, FRAME_DIM).clamp_min(1e-4))

    def _embed(self, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        batch = t.shape[0]
        t = t.reshape(batch, 1)
        times = torch.cat((t, 1 - t, torch.sin(math.pi * t), torch.cos(math.pi * t)), dim=-1)
        return torch.cat((self.time(times), self.cond(cond)), dim=-1)

    def velocity(self, x_norm: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        emb = self._embed(t, cond)
        h = self.inp(x_norm.transpose(1, 2))
        for block in self.blocks:
            h = block(h, emb)
        return self.out(nn.functional.silu(self.norm(h))).transpose(1, 2)

    def sample(self, noise: torch.Tensor, cond: torch.Tensor, steps: int = 12) -> torch.Tensor:
        """Euler integration from noise at t=1 to motion at t=0; returns raw units."""
        batch = noise.shape[0]
        t = torch.ones(batch, device=noise.device, dtype=noise.dtype)
        dt = 1.0 / steps
        x = noise
        for _ in range(steps):
            x = x - dt * self.velocity(x, t, cond)
            t = t - dt
        return x * self.x_std + self.x_mean


class ExportWrapper(nn.Module):
    def __init__(self, flow: MotionFlow, steps: int = 12):
        super().__init__()
        self.flow = flow
        self.steps = steps

    def forward(self, noise: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return self.flow.sample(noise, cond, self.steps)


def flow_loss(model: MotionFlow, x_raw: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
    x0 = (x_raw - model.x_mean) / model.x_std
    noise = torch.randn_like(x0)
    t = torch.rand(x0.shape[0], device=x0.device, dtype=x0.dtype)
    xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * noise
    target = noise - x0
    return nn.functional.mse_loss(model.velocity(xt, t, cond), target)


def build_model(config: dict | None = None) -> MotionFlow:
    config = config or {}
    return MotionFlow(hidden=int(config.get("hidden", 192)),
                      dilations=tuple(config.get("dilations", (1, 2, 4, 8, 1, 2))))
