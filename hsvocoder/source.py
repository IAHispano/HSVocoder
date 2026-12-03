"""Closed-form O(C) raised-cosine-tapered harmonic and glottal noise excitation."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def clean_source_f0(f0_100hz: torch.Tensor) -> torch.Tensor:
    """Fill unvoiced frames for smooth phase integration across voicing boundaries."""
    voiced_bool = f0_100hz > 1.0
    f0_val = f0_100hz.clamp(35.0, 2400.0)
    f0_clean = torch.where(voiced_bool, f0_val, torch.full_like(f0_val, 150.0))
    if f0_100hz.shape[1] > 1:
        next_v = F.pad(voiced_bool[:, 1:], (0, 1), value=False)
        next_f0 = F.pad(f0_val[:, 1:], (0, 1), value=150.0)
        prev_v = F.pad(voiced_bool[:, :-1], (1, 0), value=False)
        prev_f0 = F.pad(f0_val[:, :-1], (1, 0), value=150.0)
        both_adj = (~voiced_bool) & prev_v & next_v
        only_next = (~voiced_bool) & (~prev_v) & next_v
        only_prev = (~voiced_bool) & prev_v & (~next_v)
        f0_clean = torch.where(both_adj, 0.5 * (prev_f0 + next_f0), f0_clean)
        f0_clean = torch.where(only_next, next_f0, f0_clean)
        f0_clean = torch.where(only_prev, prev_f0, f0_clean)
    return f0_clean


def upsample_source_f0(clean_f0: torch.Tensor, hop: int) -> torch.Tensor:
    return F.interpolate(
        clean_f0.unsqueeze(1), scale_factor=hop, mode="linear", align_corners=False
    ).squeeze(1)


def _cosine_sum(
    x: torch.Tensor, phase: torch.Tensor, first: torch.Tensor, last: torch.Tensor
) -> torch.Tensor:
    """Exact Dirichlet cosine sum: sum_{m=first}^{last} cos(m * x + phase)."""
    count = (last - first + 1.0).clamp_min(0.0)
    x_wrap = torch.remainder(x + math.pi, 2.0 * math.pi) - math.pi
    half = torch.sin(0.5 * x_wrap)
    small = half.abs() < 1e-6
    safe_half = torch.where(small, torch.ones_like(half), half)
    kernel = torch.where(small, count, torch.sin(0.5 * count * x_wrap) / safe_half)
    return kernel * torch.cos(0.5 * (first + last) * x_wrap + phase)


def bandlimited_pulse(
    turns: torch.Tensor,
    f0: torch.Tensor,
    phases: torch.Tensor,
    top_hz: float,
    taper_hz: float = 800.0,
) -> torch.Tensor:
    """Exact O(C) raised-cosine-tapered harmonic pulse train independent of partial count."""
    classes = phases.shape[0]
    start_hz = top_hz - taper_hz
    idx = torch.arange(classes, device=f0.device, dtype=torch.float32).view(1, classes, 1)
    ph = phases.view(1, classes, 1)
    turns_c = turns.unsqueeze(1)
    x = (2.0 * math.pi * torch.remainder(classes * turns_c, 1.0)).float()
    base_ph = (2.0 * math.pi * torch.remainder(idx.double() * turns_c, 1.0)).float() + ph

    f0_u = f0.unsqueeze(1).clamp_min(35.0)
    first = (idx == 0).float()
    flat = torch.floor((start_hz / f0_u - idx) / classes)
    top = torch.ceil((top_hz / f0_u - idx) / classes) - 1.0
    slope = math.pi * classes * f0_u / taper_hz
    offset = math.pi * (idx * f0_u - start_hz) / taper_hz
    fade_first = torch.maximum(flat + 1.0, first)

    faded = (
        0.5 * _cosine_sum(x, base_ph, fade_first, top)
        + 0.25 * _cosine_sum(x + slope, base_ph + offset, fade_first, top)
        + 0.25 * _cosine_sum(x - slope, base_ph - offset, fade_first, top)
    )
    raw = (_cosine_sum(x, base_ph, first.expand_as(flat), flat) + faded).sum(dim=1)
    n_harm = (top_hz / f0_u.squeeze(1) - 0.5).clamp_min(1.0)
    return raw * torch.rsqrt(0.5 * n_harm) * 0.25


class BandlimitedSourceGenerator(nn.Module):
    """Harmonic + glottal-synchronized aperiodic excitation generator."""

    def __init__(
        self,
        sample_rate: int = 48000,
        hop_in: int = 480,
        nyquist_ratio: float = 0.99,
        ref_sample_rate: int = 48000,
    ):
        super().__init__()
        self.sample_rate = int(sample_rate)
        self.ref_sample_rate = int(ref_sample_rate)
        self.hop_in = int(hop_in)
        self.top_hz = float(nyquist_ratio) * (self.sample_rate / 2.0)
        self.sr_gain = math.sqrt(float(self.sample_rate) / float(self.ref_sample_rate))
        self.register_buffer("aligned_phases", torch.zeros(1), persistent=False)
        scatter = torch.tensor(
            [0.0, 2.39996, 4.79993, 0.91671, 3.31667, 5.71664, 1.83342], dtype=torch.float32
        )
        self.register_buffer("scatter_phases", scatter, persistent=False)

    @torch.no_grad()
    def forward(
        self,
        f0_100hz: torch.Tensor,
        vuv_conf: torch.Tensor,
        g_sil: torch.Tensor,
        init_turns: Optional[torch.Tensor] = None,
        source_f0_sr: Optional[torch.Tensor] = None,
        source_noise: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T = f0_100hz.shape
        samples = T * self.hop_in
        device = f0_100hz.device

        voiced = (f0_100hz > 1.0).float()
        if source_f0_sr is None:
            source_f0_sr = upsample_source_f0(clean_source_f0(f0_100hz), self.hop_in)
        f0_sr = source_f0_sr
        v_gate_100 = voiced * (0.35 + 0.65 * vuv_conf.clamp(0.0, 1.0)) * g_sil
        v_gate_sr = F.interpolate(
            v_gate_100.unsqueeze(1), size=samples, mode="linear", align_corners=False
        ).squeeze(1)
        sil_sr = F.interpolate(
            g_sil.unsqueeze(1), size=samples, mode="linear", align_corners=False
        ).squeeze(1)

        inc = f0_sr.double() / float(self.sample_rate)
        turns = torch.cumsum(inc, dim=-1)
        if init_turns is not None:
            turns = turns + init_turns.double()
        end_turns = torch.remainder(turns[:, -1:], 1.0)
        turns = torch.remainder(turns, 1.0)

        p_aligned = bandlimited_pulse(turns, f0_sr, self.aligned_phases, self.top_hz) * v_gate_sr
        p_scatter = bandlimited_pulse(turns, f0_sr, self.scatter_phases, self.top_hz) * v_gate_sr
        harm_wav = torch.stack([p_aligned, p_scatter], dim=1) * self.sr_gain

        if source_noise is None:
            source_noise = torch.randn(B, samples, device=device, dtype=torch.float32)
        white = source_noise * (0.25 * self.sr_gain) * sil_sr
        theta = (2.0 * math.pi * turns).float()
        n_cos = white * torch.cos(theta) * v_gate_sr
        n_sin = white * torch.sin(theta) * v_gate_sr
        noise_wav = torch.stack([white, n_cos, n_sin], dim=1)
        return harm_wav, noise_wav, end_turns
