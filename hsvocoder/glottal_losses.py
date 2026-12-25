"""Training-time fundamental phase alignment and glottal/harmonic spectral losses for HSVocoder."""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from hsvocoder.losses import SubbandEnvelopeLoss

LOCK_SECONDS: float = 0.04
SOURCE_F0_FLOOR: float = 50.0
COMPRESSION_FLOOR: float = 1e-4


@torch.no_grad()
def align_fundamental_phase(
    turns: torch.Tensor, audio: torch.Tensor, sample_rate: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Align float64 oscillator ``turns [B, S]`` to the fundamental phase of ``audio [B, S]``."""
    with torch.amp.autocast(device_type=audio.device.type, enabled=False):
        angle = 2.0 * math.pi * turns.double()
        length = int(LOCK_SECONDS * float(sample_rate)) | 1
        win = torch.hann_window(length, periodic=False, dtype=torch.float64, device=turns.device)
        win = (win / win.sum()).view(1, 1, -1).expand(2, 1, -1)
        x = audio.double()
        if x.ndim == 3:
            x = x[:, 0]
        mixed = torch.stack((x * torch.cos(angle), -x * torch.sin(angle)), dim=1)
        low = F.conv1d(mixed, win, padding=length // 2, groups=2)
        offset = torch.atan2(low[:, 1], low[:, 0]) / (2.0 * math.pi)
        return torch.remainder(turns.double() + offset, 1.0), (2.0 * torch.hypot(low[:, 0], low[:, 1])).float()


class PhaseAlignedSpectralLoss(nn.Module):
    """Complex compressed STFT loss on phase-aligned filtered harmonics vs target audio."""

    oversample: int = 4

    def __init__(
        self,
        sample_rate: int = 48000,
        hop_length: int = 480,
        fft_sizes=(576, 1152),
        hop_sizes=(144, 288),
        win_lengths=(576, 1152),
        max_hz: float = 6000.0,
        compression: float = 0.3,
    ):
        super().__init__()
        scale = float(sample_rate) / 48000.0

        def _even(v: float) -> int:
            return max(64, int(round(v / 2.0)) * 2)

        self.resolutions = [
            (_even(f * scale), _even(h * scale), _even(w * scale))
            for f, h, w in zip(fft_sizes, hop_sizes, win_lengths)
        ]
        self.sample_rate = int(sample_rate)
        self.hop_length = int(hop_length)
        self.compression = float(compression)
        for idx, (n_fft, _, win_len) in enumerate(self.resolutions):
            win = torch.hann_window(win_len)
            self.register_buffer(f"window_{idx}", win * 2.0 / win.sum(), persistent=False)
            setattr(self, f"bins_{idx}", int(min(float(max_hz), float(sample_rate) / 2.0) * n_fft / float(sample_rate)) + 1)

    def _spectrum(self, x: torch.Tensor, idx: int) -> torch.Tensor:
        n_fft, hop, win_len = self.resolutions[idx]
        spec = torch.stft(
            x, n_fft, hop, win_len, getattr(self, f"window_{idx}"), return_complex=True
        )
        spec = spec[:, : getattr(self, f"bins_{idx}")]
        mag = (spec.real.square() + spec.imag.square() + 1e-12).sqrt()
        return spec * (mag + COMPRESSION_FLOOR) ** (self.compression - 1.0)

    @torch.no_grad()
    def _alignment(self, pulses: torch.Tensor, target: torch.Tensor, f0: torch.Tensor, n_fft: int) -> torch.Tensor:
        size = self.oversample * n_fft
        corr = torch.fft.ifft(pulses * target.conj(), n=size, dim=1)
        lag = torch.fft.fftfreq(size, 1.0 / float(size), device=pulses.device) / float(self.oversample)
        period = float(self.sample_rate) / f0.clamp_min(SOURCE_F0_FLOOR)
        outside = lag.abs().view(1, -1, 1) > 0.5 * period.unsqueeze(1)
        best = corr.abs().masked_fill(outside, 0.0).argmax(dim=1, keepdim=True)
        bins = torch.arange(pulses.shape[1], device=pulses.device, dtype=torch.float32).view(1, -1, 1)
        angle = 2.0 * math.pi * bins * lag[best] / float(n_fft) - corr.gather(1, best).angle()
        return torch.polar(torch.ones_like(angle), angle)

    def forward(self, pulses: torch.Tensor, y: torch.Tensor, f0: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=y.device.type, enabled=False):
            p_f = pulses.squeeze(1).float()
            y_f = y.squeeze(1).float()
            f0_f = f0.float()
            if not (f0_f > 1.0).any():
                return y_f.new_tensor(0.0)
            loss = y_f.new_tensor(0.0)
            for idx, (n_fft, hop, _) in enumerate(self.resolutions):
                pred = self._spectrum(p_f, idx)
                tgt = self._spectrum(y_f, idx)
                frame = torch.arange(tgt.shape[-1], device=y.device) * hop // self.hop_length
                frame_f0 = f0_f[:, frame.clamp(max=f0_f.shape[-1] - 1)]
                pred = pred * self._alignment(pred, tgt, frame_f0, n_fft)
                diff = pred - tgt
                err = (diff.real.square() + diff.imag.square()).mean(dim=1)
                voiced = (frame_f0 > 1.0).to(err.dtype)
                loss = loss + (err * voiced).sum() / voiced.sum().clamp_min(1.0)
            return loss / float(len(self.resolutions))


class GlottalCycleEnvelopeLoss(nn.Module):
    """Intra-glottal-cycle high-band power modulation loss along aligned fundamental phase."""

    def __init__(
        self,
        sample_rate: int = 48000,
        hop_length: int = 480,
        band_edges=(3000.0, 6000.0, 12000.0, 24000.0),
        harmonics: int = 6,
        hop: int = 256,
        delays: int = 256,
    ):
        super().__init__()
        self.hop_length = int(hop_length)
        self.hop = max(64, int(round(hop * float(sample_rate) / 48000.0)))
        self.bands = SubbandEnvelopeLoss(sample_rate=sample_rate, band_edges=band_edges)
        win = torch.hann_window(int(LOCK_SECONDS * float(sample_rate)) | 1, periodic=False)
        self.register_buffer("window", (win / win.sum()).view(1, 1, -1), persistent=False)
        order = torch.arange(1, int(harmonics) + 1)
        self.register_buffer("order", order.view(1, -1, 1), persistent=False)
        angle = -2.0 * math.pi * order.view(-1, 1) * torch.arange(int(delays)) / float(delays)
        self.register_buffer("delays", torch.polar(torch.ones_like(angle), angle), persistent=False)

    def _coefficients(self, x: torch.Tensor, turns: torch.Tensor):
        envs, means = self.bands._envelopes(x)
        power = envs.square()
        angle = -2.0 * math.pi * torch.remainder(self.order * turns.unsqueeze(1), 1.0).float()
        moving = power.unsqueeze(2) * torch.polar(torch.ones_like(angle), angle).unsqueeze(1)
        B, bands, harms, length = moving.shape
        moving = torch.view_as_real(moving).permute(0, 1, 2, 4, 3).reshape(-1, 1, length)
        moving = F.conv1d(moving, self.window, stride=self.hop).view(B, bands, harms, 2, -1)
        mean = F.conv1d(power.reshape(-1, 1, length), self.window, stride=self.hop).view(B, bands, 1, -1)
        return torch.complex(moving[:, :, :, 0], moving[:, :, :, 1]) / mean.clamp_min(1e-4), means > 1e-4

    def forward(
        self, y_hat: torch.Tensor, y: torch.Tensor, turns: torch.Tensor, f0: torch.Tensor
    ) -> torch.Tensor:
        if len(self.bands.edges) < 2 or y.shape[-1] <= self.window.shape[-1]:
            return y_hat.new_tensor(0.0)
        with torch.amp.autocast(device_type=y.device.type, enabled=False):
            f0_f = f0.float()
            if not (f0_f > 1.0).any():
                return y_hat.new_tensor(0.0)
            gen, _ = self._coefficients(y_hat.squeeze(1).float(), turns)
            with torch.no_grad():
                tgt, audible = self._coefficients(y.squeeze(1).float(), turns)
                cross = (gen * tgt.conj() * audible.unsqueeze(-1)).sum(dim=1)
                best = torch.einsum("bhf,hd->bdf", cross, self.delays).real.argmax(dim=1)
            gen = gen * self.delays[:, best].permute(1, 0, 2).unsqueeze(1)
            diff = gen - tgt
            err = (diff.real.square() + diff.imag.square()).mean(dim=2)
            centre = torch.arange(err.shape[-1], device=y.device) * self.hop + self.window.shape[-1] // 2
            voiced = f0_f[:, (centre // self.hop_length).clamp(max=f0_f.shape[-1] - 1)] > 1.0
            weight = (audible & voiced.unsqueeze(1)).to(err.dtype)
            return (err * weight).sum() / weight.sum().clamp_min(1.0)


class HarmonicPeakValleyLoss(nn.Module):
    """Per-band harmonic-peak vs inter-harmonic-valley contrast & level loss (2-20 kHz)."""

    def __init__(
        self,
        sample_rate: int = 48000,
        hop_length: int = 480,
        nyquist_margin: float = 0.95,
        band_edges=(1000, 2000, 4000, 5000, 6000, 7000, 8000, 10000, 12000, 15000, 18000),
    ):
        super().__init__()
        self.sample_rate = int(sample_rate)
        self.hop_length = int(hop_length)
        self.fft_size = 8 * self.hop_length
        self.top = float(nyquist_margin) * float(sample_rate) / 2.0
        self.bin_hz = float(sample_rate) / float(self.fft_size)
        valid_edges = [float(hz) for hz in band_edges if float(hz) < self.top]
        self.bands = len(valid_edges) + 1
        self.register_buffer("window", torch.hann_window(self.fft_size), persistent=False)
        self.register_buffer("band_edges", torch.tensor(valid_edges, dtype=torch.float32), persistent=False)

    def _log_spectrum(self, x: torch.Tensor, frames: int) -> torch.Tensor:
        pad = self.fft_size // 2 - self.hop_length // 2
        x = F.pad(x, (pad, pad))
        c_spec = torch.stft(
            x, self.fft_size, self.hop_length, self.fft_size, self.window, center=False, return_complex=True
        )
        spec = (c_spec.real.square() + c_spec.imag.square() + 1e-12).sqrt()
        return torch.log(spec[..., :frames] + 1e-5).transpose(1, 2)

    def _band_peak_valley(self, audio: torch.Tensor, f0: torch.Tensor):
        f0_f = f0.float()
        voiced = f0_f > 1.0
        if not voiced.any():
            return None
        frames = f0_f.shape[-1]
        spec = self._log_spectrum(audio.squeeze(1).float(), frames)

        low = f0_f[voiced].min().clamp_min(SOURCE_F0_FLOOR)
        n_h = max(1, int(self.top / float(low)))
        harmonics = torch.arange(1, n_h + 1, device=f0.device, dtype=torch.float32)
        peaks = f0_f.unsqueeze(-1) * harmonics
        valid = voiced.unsqueeze(-1) & (peaks + 0.5 * f0_f.unsqueeze(-1) < self.top)
        if not valid.any():
            return None

        size = spec.shape[-1]
        width = max(1, int(math.ceil(float(f0_f.max()) / 4.0 / self.bin_hz)))
        offsets = torch.arange(-width, width + 1, device=f0.device)
        centre = torch.round(peaks / self.bin_hz).long()
        index = (centre.unsqueeze(-1) + offsets).clamp(0, size - 1)
        inside = offsets.abs() <= (f0_f / 4.0 / self.bin_hz).unsqueeze(-1).unsqueeze(-1)

        pos = ((peaks + 0.5 * f0_f.unsqueeze(-1)) / self.bin_hz).clamp(0, size - 1)
        lower = pos.floor().long().clamp(max=size - 2)
        w = pos - lower

        vals = spec.gather(-1, index.flatten(2)).view(index.shape)
        pk = vals.masked_fill(~inside, -1e4).amax(dim=-1)
        vl = spec.gather(-1, lower) * (1.0 - w) + spec.gather(-1, lower + 1) * w

        members = (F.one_hot(torch.bucketize(peaks, self.band_edges), self.bands) * valid.unsqueeze(-1)).float()
        count = members.sum(dim=(1, 2))
        if not (count > 0).any():
            return None

        p_mean = torch.einsum("bth,bthn->bn", pk.masked_fill(~valid, 0.0), members) / count.clamp_min(1.0)
        v_mean = torch.einsum("bth,bthn->bn", vl.masked_fill(~valid, 0.0), members) / count.clamp_min(1.0)
        return p_mean, v_mean, count

    def forward(self, y_hat: torch.Tensor, y: torch.Tensor, f0: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=y.device.type, enabled=False):
            res_g = self._band_peak_valley(y_hat, f0)
            if res_g is None:
                return y_hat.new_tensor(0.0)
            res_t = self._band_peak_valley(y, f0)
            if res_t is None:
                return y_hat.new_tensor(0.0)
            pg, vg, count = res_g
            pt, vt, _ = res_t
            diff = ((pg - vg) - (pt - vt)).abs() + (0.5 * (pg + vg) - 0.5 * (pt + vt)).abs()
            return diff[count > 0].mean()
