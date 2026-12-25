"""Spectral basis, speaker-free ConvNeXt/FreqCoord blocks, Mel pitch head, and artifact controls."""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hsvocoder.mel import mel_frequencies


def stabilize_harmonic_log_envelope(
    h_log_erb: torch.Tensor,
    f0_100hz: torch.Tensor,
    erb_hz: torch.Tensor,
    med_k: int = 7,
    margin: float = 0.85,
) -> torch.Tensor:
    """Suppress isolated high-frequency harmonic filter spikes at voicing boundaries and mid-vowel."""
    B, C, E, T_stft = h_log_erb.shape
    if T_stft < med_k:
        return h_log_erb

    voiced_100 = (f0_100hz > 1.0).float()
    v_pad = F.pad(voiced_100.unsqueeze(1), (2, 2), mode="replicate")
    interior_100 = (F.avg_pool1d(v_pad, kernel_size=5, stride=1) > (1.0 - 1e-4)).squeeze(1)
    interior_stft = F.interpolate(interior_100.float().unsqueeze(1), size=T_stft, mode="nearest") > 0.5

    r = 6
    masked = torch.where(interior_stft.unsqueeze(1), h_log_erb, torch.full_like(h_log_erb, -12.0))
    flat = masked.reshape(B * C * E, 1, T_stft)
    local_ceil = F.max_pool1d(F.pad(flat, (r, r), mode="replicate"), kernel_size=2 * r + 1, stride=1).view(
        B, C, E, T_stft
    )
    has_int = (
        F.max_pool1d(F.pad(interior_stft.float(), (r, r), mode="replicate"), kernel_size=2 * r + 1, stride=1) > 0.5
    )

    hf_w = ((erb_hz.to(device=h_log_erb.device, dtype=h_log_erb.dtype) - 1600.0) / 1400.0).clamp(0.0, 1.0)
    hf_w = hf_w.view(1, 1, E, 1)
    fallback_cap = torch.where(hf_w > 0.5, torch.full_like(h_log_erb, -2.5), h_log_erb)
    boundary_cap = torch.where(has_int.unsqueeze(1), local_ceil + 0.25 + 1.5 * (1.0 - hf_w), fallback_cap)
    h_stab = torch.where(interior_stft.unsqueeze(1), h_log_erb, torch.minimum(h_log_erb, boundary_cap))

    half = med_k // 2
    pad_t = F.pad(h_stab, (half, half, 0, 0), mode="replicate")
    med = pad_t.unfold(-1, med_k, 1).median(dim=-1).values
    excess = (h_stab - (med + margin)).clamp_min(0.0)
    capped_excess = 0.3 * torch.tanh(excess / 0.3)
    h_stab = h_stab - hf_w * (excess - capped_excess)

    v_stft = F.interpolate(voiced_100.unsqueeze(1), size=T_stft, mode="linear", align_corners=False)
    unv_damp = (v_stft / 0.25).clamp(0.15, 1.0).log().unsqueeze(1)
    return h_stab + hf_w * unv_damp


def synthesis_artifact_gains(
    f0: torch.Tensor,
    confidence: torch.Tensor,
    frequency: torch.Tensor,
    frames: int,
    nyquist: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return separate harmonic-transition and aperiodic gains on the synthesis grid."""

    def on_grid(curve: torch.Tensor) -> torch.Tensor:
        return F.interpolate(curve.unsqueeze(1).float(), size=frames, mode="linear", align_corners=False)

    voiced = f0 > 1.0
    previous = F.pad(voiced[:, :-1], (1, 0), value=True)
    following = F.pad(voiced[:, 1:], (0, 1), value=True)
    weak_boundary = voiced & ~(previous & following) & (confidence < 0.2)
    boundary = F.max_pool1d(weak_boundary.unsqueeze(1).float(), 5, stride=1, padding=2)
    boundary = F.interpolate(boundary, size=frames, mode="linear", align_corners=False)
    harmonic_gain = 1.0 - 0.95 * boundary * ((frequency - 5000.0) / 4000.0).clamp(0.0, 1.0)

    pitch = on_grid(f0)
    vuv = on_grid(confidence).clamp(0.0, 1.0)
    below_pitch = ((0.95 - frequency / pitch.clamp_min(1.0)) / 0.23).clamp(0.0, 1.0)
    high_pitch = ((pitch - 250.0) / 80.0).clamp(0.0, 1.0)
    below_pitch_low = ((0.80 - frequency / pitch.clamp_min(1.0)) / 0.18).clamp(0.0, 1.0)
    mid_pitch = ((pitch - 90.0) / 50.0).clamp(0.0, 1.0)
    sub_f0_att = torch.maximum(below_pitch * high_pitch * vuv, 0.85 * below_pitch_low * mid_pitch * vuv)
    voiced_mix = ((pitch - 200.0) / 140.0).clamp(0.0, 1.0) * (vuv / 0.65).clamp(0.0, 1.0)
    voiced_band = ((4400.0 - frequency) / 2600.0).clamp(0.0, 1.0)
    rumble_taper = ((frequency - 55.0) / 45.0).clamp(0.0, 1.0)
    unvoiced = (1.0 - vuv / 0.45).clamp(0.0, 1.0)
    unvoiced_low_band = ((340.0 - frequency) / 180.0).clamp(0.0, 1.0)
    nyquist_taper = ((0.99 - frequency / nyquist) / 0.065).clamp(0.0, 1.0)
    noise_gain = (
        rumble_taper
        * nyquist_taper
        * (1.0 - 0.9 * voiced_mix * voiced_band)
        * (1.0 - sub_f0_att)
        * (1.0 - 0.8 * unvoiced * unvoiced_low_band)
    )
    return harmonic_gain, noise_gain


def taper_excess_upper_noise(
    noise: torch.Tensor, confidence: torch.Tensor, frequency: torch.Tensor
) -> torch.Tensor:
    """Limit excess upper-band aperiodic energy during unvoiced consonants."""
    upper = ((frequency - 10500.0) / 1500.0).clamp(0.0, 1.0)
    mid = ((frequency - 4500.0) / 1000.0).clamp(0.0, 1.0) * (1.0 - upper)
    power = noise.abs().square()

    def band_power(weight: torch.Tensor) -> torch.Tensor:
        frame_power = (power * weight).sum(dim=1, keepdim=True)
        return F.avg_pool1d(F.pad(frame_power, (1, 1), mode="replicate"), 3, stride=1)

    budget = 0.45 * band_power(mid)
    excess_db = 10.0 * torch.log10((band_power(upper) + 1e-8) / (budget + 1e-8))
    excess = (excess_db - 0.25).clamp_min(0.0)
    knee = excess.clamp_max(1.5)
    reduction_db = knee.square() / 3.0 + (excess - knee)
    amplitude = torch.exp(-math.log(10.0) / 20.0 * reduction_db).clamp_min(math.sqrt(0.05))
    vuv = F.interpolate(confidence.unsqueeze(1).float(), size=noise.shape[-1], mode="linear", align_corners=False)
    unvoiced = (1.0 - vuv / 0.65).clamp(0.0, 1.0)
    return noise * (1.0 - (1.0 - amplitude) * upper * unvoiced)


def build_erb_interpolation_matrix(
    n_bands: int = 256, n_fft: int = 2048, win_length: int = 960, sr: int = 48000
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build Mel/ERB partition-of-unity basis ``W_erb`` and liftered minimum-phase basis ``W_minphase``."""
    n_bins = n_fft // 2 + 1
    freqs = np.linspace(0.0, sr / 2.0, n_bins, dtype=np.float64)
    centers = mel_frequencies(n_mels=n_bands, fmin=0.0, fmax=sr / 2.0).astype(np.float64)
    centers[0] = 0.0
    centers[-1] = sr / 2.0

    W = np.zeros((n_bands, n_bins), dtype=np.float64)
    for b in range(n_bands):
        c = centers[b]
        left = centers[b - 1] if b > 0 else -1.0
        right = centers[b + 1] if b < n_bands - 1 else sr / 2.0 + 1.0
        if b > 0:
            m_l = (freqs >= left) & (freqs <= c)
            W[b, m_l] = (freqs[m_l] - left) / max(c - left, 1e-8)
        if b < n_bands - 1:
            m_r = (freqs >= c) & (freqs <= right)
            W[b, m_r] = (right - freqs[m_r]) / max(right - c, 1e-8)
    W = W / np.maximum(W.sum(axis=0, keepdims=True), 1e-8)

    W_t = torch.from_numpy(W.astype(np.float32))
    cep = torch.fft.irfft(W_t, n=n_fft, dim=-1)
    fold = torch.zeros(n_fft, dtype=torch.float32)
    fold[0] = 1.0
    fold[1 : n_fft // 2] = 2.0
    fold[n_fft // 2] = 1.0
    quef = torch.arange(n_fft, dtype=torch.float32)
    lifter = torch.where(
        quef < win_length // 2,
        0.5 * (1.0 + torch.cos(math.pi * quef / (win_length // 2))),
        torch.zeros_like(quef),
    )
    lifter[0] = 1.0
    min_spec = torch.fft.rfft(cep * fold * lifter, n=n_fft, dim=-1)
    return W_t, min_spec.imag.contiguous()


class ConvNeXtBlock1D(nn.Module):
    """Speaker-free 1D ConvNeXt-GLU residual block with bounded right lookahead."""

    def __init__(
        self,
        dim: int,
        kernel_size: int = 7,
        dilation: int = 1,
        lookahead: int = 0,
        expansion: int = 2,
    ):
        super().__init__()
        total_pad = (kernel_size - 1) * dilation
        self.pad_right = min(lookahead, total_pad)
        self.pad_left = total_pad - self.pad_right
        self.dwconv = nn.Conv1d(dim, dim, kernel_size, dilation=dilation, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pw1 = nn.Linear(dim, dim * expansion * 2)
        self.pw2 = nn.Linear(dim * expansion, dim)
        self.gamma = nn.Parameter(torch.full((1, dim, 1), 0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_pad = F.pad(x, (self.pad_left, self.pad_right))
        h = self.dwconv(x_pad).transpose(1, 2)
        h = self.norm(h)
        a, b = self.pw1(h).chunk(2, dim=-1)
        h = self.pw2(F.silu(a) * b).transpose(1, 2)
        return x + self.gamma * h


def soft_headroom_limit(x: torch.Tensor, knee: float = 0.85, ceiling: float = 0.995) -> torch.Tensor:
    """Exact identity for ``|x| <= knee`` with C1-smooth tanh soft-clipping in ``(knee, ceiling)``.

    Replaces global ``torch.tanh(x)`` so normal vocal transients in ``[-0.85, 0.85]`` suffer
    zero crest-factor compression while preventing digital clipping above ``+-0.995``.
    """
    headroom = max(ceiling - knee, 1e-4)
    ax = x.abs()
    excess = (ax - knee).clamp_min(0.0)
    limited = knee + headroom * torch.tanh(excess / headroom)
    return torch.where(ax <= knee, x, torch.sign(x) * limited)


class CausalFreqGroupNorm(nn.Module):
    """Per-frame GroupNorm over ``(C // num_groups, F)`` with zero cross-time leakage.

    Matches the parameter count and state-dict keys (``weight``, ``bias``) of
    ``nn.GroupNorm(num_groups, num_channels)`` while guaranteeing offline and
    low-latency streaming share identical per-frame normalization statistics.
    """

    def __init__(self, num_groups: int, num_channels: int, eps: float = 1e-5):
        super().__init__()
        self.num_groups = int(num_groups)
        self.num_channels = int(num_channels)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, F_bins, T = x.shape
        y = x.permute(0, 3, 1, 2).reshape(B * T, C, F_bins)
        y = F.group_norm(y, self.num_groups, self.weight, self.bias, self.eps)
        return y.view(B, T, C, F_bins).permute(0, 2, 3, 1)


class FreqCoordBlock2D(nn.Module):
    """Speaker-free 2D Frequency-Time ConvNeXt-GLU block with bounded time lookahead."""

    def __init__(
        self,
        channels: int,
        k_freq: int = 7,
        k_time: int = 3,
        lookahead: int = 0,
        causal_norm: bool = True,
    ):
        super().__init__()
        self.pad_f = k_freq // 2
        self.pad_t_right = min(lookahead, k_time - 1)
        self.pad_t_left = (k_time - 1) - self.pad_t_right
        self.dw = nn.Conv2d(channels, channels, (k_freq, k_time), groups=channels)
        groups = 8 if channels % 8 == 0 else (4 if channels % 4 == 0 else 1)
        self.norm = CausalFreqGroupNorm(groups, channels) if causal_norm else nn.GroupNorm(groups, channels)
        self.pw1 = nn.Conv2d(channels, channels * 2, 1)
        self.pw2 = nn.Conv2d(channels, channels, 1)
        self.gamma = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.pad(x, (self.pad_t_left, self.pad_t_right, self.pad_f, self.pad_f))
        h = self.norm(self.dw(h))
        a, b = self.pw1(h).chunk(2, dim=1)
        h = self.pw2(F.silu(a) * b)
        return x + self.gamma * h


def estimate_energy_db_from_mel(log_mel: torch.Tensor) -> torch.Tensor:
    """Calibrated analytic 10 ms dBFS loudness estimate from a natural-log Mel spectrogram.

    Args:
        log_mel: ``[B, n_mels, T]`` natural-log Mel spectrogram.

    Returns:
        ``[B, T]`` estimated frame energy in dBFS (clamped to ``[-100, 0]``).
    """
    # log-mean-exp of 2 * log_mel approximates log(mean_band_power); scale to dB with
    # Slaney-normalized STFT magnitude calibration offset.
    scaled = 2.0 * log_mel.float()
    max_v = scaled.max(dim=1, keepdim=True).values
    log_mean_p = max_v.squeeze(1) + torch.log(torch.exp(scaled - max_v).mean(dim=1).clamp_min(1e-12))
    # Empirical Slaney-Mel to RMS calibration offset (~ -4.5 dB for 2048-pt Hann STFT)
    db = (10.0 / math.log(10.0)) * log_mean_p - 4.5
    return db.clamp(-100.0, 0.0)


class MelPitchHead(nn.Module):
    """Lightweight bounded-lookahead F0 / VUV / energy predictor from 100 Hz log-Mel.

    Enables Mel-only drop-in synthesis (``vocoder(mel)``) without an external pitch tracker
    while adding < 0.4M parameters and 10 ms lookahead (within the encoder's 20 ms budget).
    """

    def __init__(
        self,
        n_mels: int = 128,
        hidden_dim: int = 128,
        n_layers: int = 3,
        f0_min: float = 40.0,
        f0_max: float = 1600.0,
    ):
        super().__init__()
        self.f0_min = float(f0_min)
        self.f0_max = float(f0_max)
        self.in_proj = nn.Conv1d(n_mels, hidden_dim, kernel_size=3, padding=1)
        cfg = [(1, 1), (2, 0), (4, 0), (1, 0)][:n_layers]
        self.blocks = nn.ModuleList(
            [ConvNeXtBlock1D(hidden_dim, kernel_size=5, dilation=d, lookahead=la, expansion=2) for d, la in cfg]
        )
        self.norm = nn.LayerNorm(hidden_dim, eps=1e-6)
        self.out_proj = nn.Linear(hidden_dim, 3)  # [log2_f0_norm, vuv_logit, energy_residual_db]
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self, log_mel: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict pitch, voicing, and calibrated loudness from ``[B, n_mels, T]`` log-Mel.

        Returns:
            ``(f0_hz, vuv_prob, energy_db, log_f0_norm, vuv_logits)`` each of shape ``[B, T]``.
        """
        h = self.in_proj(log_mel)
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h.transpose(1, 2))
        raw = self.out_proj(h).float()
        log_f0_norm = raw[..., 0]  # 0.0 corresponds to 200 Hz, +/-1.0 is +/-2 octaves
        vuv_logits = raw[..., 1]
        energy_res = raw[..., 2].clamp(-20.0, 20.0)

        vuv_prob = torch.sigmoid(vuv_logits)
        f0_cont = (200.0 * torch.pow(2.0, (log_f0_norm * 2.0).clamp(-3.0, 3.5))).clamp(self.f0_min, self.f0_max)
        f0_hz = torch.where(vuv_prob > 0.5, f0_cont, torch.zeros_like(f0_cont))
        energy_db = (estimate_energy_db_from_mel(log_mel) + energy_res).clamp(-100.0, 0.0)
        return f0_hz, vuv_prob, energy_db, log_f0_norm, vuv_logits
