"""Dual-domain Multi-Period + Multi-Resolution Hann STFT discriminator for HSVocoder."""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm


class CompactPeriodDisc(nn.Module):
    """Lightweight Multi-Period Discriminator sub-network operating on 2D reshaped waveforms."""

    def __init__(self, period: int):
        super().__init__()
        self.period = int(period)
        chs = [1, 16, 64, 256, 512, 512]
        strides = [3, 3, 3, 3, 1]
        self.convs = nn.ModuleList(
            [
                weight_norm(nn.Conv2d(chs[i], chs[i + 1], (5, 1), (strides[i], 1), padding=(2, 0)))
                for i in range(len(strides))
            ]
        )
        self.post = weight_norm(nn.Conv2d(512, 1, (3, 1), 1, padding=(1, 0)))

    def forward(self, x: torch.Tensor):
        fmap = []
        B, C, T = x.shape
        if T % self.period != 0:
            x = F.pad(x, (0, self.period - (T % self.period)), mode="reflect")
        x = x.view(B, C, -1, self.period)
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            fmap.append(x)
        x = self.post(x)
        fmap.append(x)
        return torch.flatten(x, 1, -1), fmap


class HannSTFTDisc(nn.Module):
    """Multi-Resolution STFT Discriminator operating on linear + log magnitude spectra."""

    def __init__(self, n_fft: int, hop: int, win: int):
        super().__init__()
        self.n_fft = int(n_fft)
        self.hop = int(hop)
        self.win = int(win)
        self.register_buffer("window", torch.hann_window(self.win), persistent=False)
        self.convs = nn.ModuleList(
            [
                weight_norm(nn.Conv2d(2, 32, (3, 9), stride=(1, 1), padding=(1, 4))),
                weight_norm(nn.Conv2d(32, 32, (3, 9), stride=(2, 2), padding=(1, 4))),
                weight_norm(nn.Conv2d(32, 64, (3, 9), stride=(2, 2), padding=(1, 4))),
                weight_norm(nn.Conv2d(64, 64, (3, 9), stride=(2, 2), padding=(1, 4))),
                weight_norm(nn.Conv2d(64, 64, (3, 3), stride=(1, 1), padding=(1, 1))),
            ]
        )
        self.post = weight_norm(nn.Conv2d(64, 1, (3, 3), 1, padding=(1, 1)))

    def forward(self, x: torch.Tensor):
        fmap = []
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            stft = torch.stft(
                x.float().squeeze(1),
                self.n_fft,
                self.hop,
                self.win,
                self.window,
                center=True,
                return_complex=True,
            )
            mag = stft.abs()
            log_mag = torch.log(mag.clamp_min(1e-5))
            h = torch.stack([mag, log_mag], dim=1).transpose(2, 3).to(x.dtype)
        for conv in self.convs:
            h = F.leaky_relu(conv(h), 0.1)
            fmap.append(h)
        h = self.post(h)
        fmap.append(h)
        return torch.flatten(h, 1, -1), fmap


class DualDomainDiscriminator(nn.Module):
    """Combined 5-period MPD (2, 3, 5, 7, 11) + 3-scale Hann STFT discriminator."""

    def __init__(self, sample_rate: int = 48000):
        super().__init__()
        if int(sample_rate) >= 32000:
            stft_scales = [(512, 128, 512), (1024, 256, 1024), (2048, 512, 2048)]
        else:
            stft_scales = [(256, 64, 256), (512, 128, 512), (1024, 256, 1024)]
        self.discs = nn.ModuleList(
            [CompactPeriodDisc(p) for p in (2, 3, 5, 7, 11)]
            + [HannSTFTDisc(n_fft, hop, win) for n_fft, hop, win in stft_scales]
        )

    def forward(self, y: torch.Tensor, y_hat: torch.Tensor):
        y_rs, y_gs, f_rs, f_gs = [], [], [], []
        for d in self.discs:
            yr, fr = d(y)
            yg, fg = d(y_hat)
            y_rs.append(yr)
            y_gs.append(yg)
            f_rs.append(fr)
            f_gs.append(fg)
        return y_rs, y_gs, f_rs, f_gs


# ---------------------------------------------------------------------------
# Multi-Domain SAN Discriminator Suite (HSVC V5 parity, arXiv:2301.12811)
# 12 SAN-headed branches: 5 MPD + 3 Compressed STFT Mag + 3 HF Phase + 1 Hilbert Envelope
# ---------------------------------------------------------------------------


def _normalize_san_weight(weight: torch.Tensor) -> torch.Tensor:
    shape = (weight.shape[0],) + (1,) * (weight.ndim - 1)
    norm = weight.flatten(1).norm(p=2, dim=1).clamp_min(1e-12)
    return weight / norm.view(shape)


class SANConv2d(nn.Conv2d):
    """Slicing Adversarial Network 2D projection head (BigVSAN / ICLR 2024)."""

    SCALE_MIN: float = 1e-4
    SCALE_MAX: float = 4.0

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        scale = self.weight.detach().flatten(1).norm(p=2, dim=1).clamp_min(1e-12)
        self.weight = nn.Parameter(self.weight.detach() / scale.view(-1, 1, 1, 1))
        self.scale = nn.Parameter(scale)
        if self.bias is not None:
            self.bias = nn.Parameter(
                torch.zeros(self.in_channels, device=self.weight.device, dtype=self.weight.dtype)
            )

    def forward(self, x: torch.Tensor, san_training: bool = False):
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x_f = x.float()
            direction = _normalize_san_weight(self.weight.float())
            scale = self.scale.float().clamp(self.SCALE_MIN, self.SCALE_MAX).view(1, self.out_channels, 1, 1)
            if self.bias is not None:
                x_f = x_f + self.bias.float().view(1, self.in_channels, 1, 1)
            if not san_training:
                return F.conv2d(x_f, direction, None, self.stride, self.padding, self.dilation, self.groups) * scale
            fun_out = (
                F.conv2d(x_f, direction.detach(), None, self.stride, self.padding, self.dilation, self.groups) * scale
            )
            dir_out = (
                F.conv2d(x_f.detach(), direction, None, self.stride, self.padding, self.dilation, self.groups)
                * scale.detach()
            )
            return fun_out, dir_out

    @torch.no_grad()
    def normalize_weight(self) -> None:
        self.weight.copy_(_normalize_san_weight(self.weight))


def _san_output(head: nn.Module, x: torch.Tensor, san_training: bool, flatten: bool = True):
    out = head.post(x, san_training=san_training)
    if flatten:
        if san_training:
            return (torch.flatten(out[0], 1, -1), torch.flatten(out[1], 1, -1))
        return torch.flatten(out, 1, -1)
    return out


class SANPeriodDisc(nn.Module):
    """Multi-Period Discriminator with SAN projection head and FP32 waveform input."""

    def __init__(self, period: int, max_channels: int = 256):
        super().__init__()
        self.period = int(period)
        chs = [1, 32, min(128, max_channels), min(512, max_channels), max_channels, max_channels]
        strides = [3, 3, 3, 3, 1]
        self.convs = nn.ModuleList(
            [
                weight_norm(nn.Conv2d(chs[i], chs[i + 1], (5, 1), (strides[i], 1), padding=(2, 0)))
                for i in range(len(strides))
            ]
        )
        self.post = SANConv2d(chs[-1], 1, (3, 1), padding=(1, 0))

    def forward(self, x: torch.Tensor, san_training: bool = False):
        B, C, T = x.shape
        if T % self.period != 0:
            x = F.pad(x, (0, self.period - (T % self.period)), mode="reflect")
        x = x.view(B, C, -1, self.period)
        fmap = []
        for idx, conv in enumerate(self.convs):
            if idx == 0:
                with torch.amp.autocast(device_type=x.device.type, enabled=False):
                    x = F.leaky_relu(conv(x.float()), 0.1)
            else:
                x = F.leaky_relu(conv(x), 0.1)
            fmap.append(x)
        return _san_output(self, x, san_training, flatten=True), fmap


class SANCompressedSTFTDisc(nn.Module):
    """Power-compressed STFT magnitude or HF phase-relation discriminator with SAN head."""

    KERNEL_SIZES = ((7, 5), (5, 3), (5, 3), (3, 3), (3, 3), (3, 3))
    STRIDES = ((2, 2), (2, 1), (2, 2), (2, 1), (2, 2), (1, 1))
    PHASE_FLOOR = 1e-3

    def __init__(
        self,
        n_fft: int,
        hop: int,
        win: int,
        channels: int = 32,
        first_channels: int = 16,
        compression: float = 0.3,
        floor: float = 1e-3,
        phase: bool = False,
        min_bin: int = 0,
    ):
        super().__init__()
        self.n_fft = int(n_fft)
        self.hop = int(hop)
        self.win = int(win)
        self.compression = float(compression)
        self.floor = float(floor)
        self.phase = bool(phase)
        self.min_bin = int(min_bin)
        self.register_buffer("window", torch.hann_window(self.win), persistent=False)
        in_ch = 5 if self.phase else 1
        self.input_conv = weight_norm(nn.Conv2d(in_ch, first_channels, 1))
        self.convs = nn.ModuleList(
            [
                weight_norm(
                    nn.Conv2d(
                        first_channels if idx == 0 else channels,
                        channels,
                        k,
                        stride=s,
                        padding=(k[0] // 2, k[1] // 2),
                    )
                )
                for idx, (k, s) in enumerate(zip(self.KERNEL_SIZES, self.STRIDES))
            ]
        )
        self.post = SANConv2d(channels, 1, 1)

    def _phase_relations(self, spec: torch.Tensor) -> torch.Tensor:
        spec_sq = spec.real.square() + spec.imag.square()
        rms = (spec_sq.mean(dim=(1, 2), keepdim=True) + 1e-12).sqrt()
        spec = spec / (rms + 1e-8)
        spec_mag = (spec.real.square() + spec.imag.square() + 1e-12).sqrt()
        mag = (spec_mag + self.PHASE_FLOOR) ** self.compression - self.PHASE_FLOOR ** self.compression
        bins = torch.arange(self.min_bin, self.min_bin + spec.shape[1], device=spec.device, dtype=torch.float32)
        adv_ang = -2.0 * math.pi * bins * float(self.hop) / float(self.n_fft)
        own = torch.polar(torch.ones_like(adv_ang), adv_ang)
        advance = spec[..., 1:] * spec[..., :-1].conj() * own.view(1, -1, 1)
        step = spec[:, 1:] * spec[:, :-1].conj()
        floor_sq = self.PHASE_FLOOR ** 2
        adv_mag = (advance.real.square() + advance.imag.square() + 1e-12).sqrt()
        step_mag = (step.real.square() + step.imag.square() + 1e-12).sqrt()
        advance = advance / (adv_mag + floor_sq) * mag[..., 1:]
        step = step / (step_mag + floor_sq) * mag[:, 1:]
        return torch.cat(
            (
                mag.unsqueeze(1),
                F.pad(torch.view_as_real(advance).permute(0, 3, 1, 2), (1, 0)),
                F.pad(torch.view_as_real(step).permute(0, 3, 1, 2), (0, 0, 1, 0)),
            ),
            dim=1,
        )

    def forward(self, x: torch.Tensor, san_training: bool = False):
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            spec = torch.stft(
                x.squeeze(1).float(),
                self.n_fft,
                self.hop,
                self.win,
                self.window,
                center=True,
                return_complex=True,
            )[:, self.min_bin :]
            if self.phase:
                h = self._phase_relations(spec)
            else:
                mag = (spec.real.square() + spec.imag.square() + 1e-12).sqrt().unsqueeze(1) / (0.5 * float(self.win))
                h = (mag + self.floor) ** self.compression
            h = F.leaky_relu(self.input_conv(h.float()), 0.1)
        fmap = []
        for conv in self.convs:
            h = F.leaky_relu(conv(h), 0.1)
            fmap.append(h)
        return _san_output(self, h, san_training, flatten=True), fmap


class SANEnvelopeDisc(nn.Module):
    """High-band Hilbert analytic-envelope discriminator with SAN projection head."""

    def __init__(
        self,
        sample_rate: int = 48000,
        band_edges_hz: Tuple[float, ...] = (3000.0, 6000.0, 12000.0, 24000.0),
        downsample: int = 4,
        ramp_hz: float = 500.0,
    ):
        super().__init__()
        self.sample_rate = float(sample_rate)
        nyq = self.sample_rate / 2.0
        edges = sorted({min(float(hz), nyq) for hz in band_edges_hz if float(hz) < nyq} | {nyq})
        if len(edges) < 2:
            edges = [nyq * 0.25, nyq]
        self.band_edges = edges
        self.downsample = int(downsample)
        self.ramp_hz = float(ramp_hz)

        in_ch = len(self.band_edges) - 1
        channels = (32, 64, 128, 128, 128)
        strides = (2, 2, 2, 2, 1)
        self.convs = nn.ModuleList()
        for out_ch, st in zip(channels, strides):
            self.convs.append(weight_norm(nn.Conv2d(in_ch, out_ch, (9, 1), (st, 1), (4, 0))))
            in_ch = out_ch
        self.post = SANConv2d(in_ch, 1, (3, 1), padding=(1, 0))

    def _masks(self, freqs: torch.Tensor) -> torch.Tensor:
        nyq = self.sample_rate / 2.0
        masks = []
        for lo, hi in zip(self.band_edges[:-1], self.band_edges[1:]):
            m = ((freqs - lo) / self.ramp_hz + 0.5).clamp(0.0, 1.0)
            if hi < nyq:
                m = m * ((hi - freqs) / self.ramp_hz + 0.5).clamp(0.0, 1.0)
            masks.append(m)
        return torch.stack(masks)

    def forward(self, x: torch.Tensor, san_training: bool = False):
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x_f = x.squeeze(1).float()
            samples = x_f.shape[-1]
            freqs = torch.fft.rfftfreq(samples, 1.0 / self.sample_rate, device=x_f.device)
            spec = torch.fft.rfft(x_f).unsqueeze(1) * (2.0 * self._masks(freqs))
            analytic = torch.fft.ifft(spec, n=samples)
            env = (analytic.real.square() + analytic.imag.square() + 1e-12).sqrt()
            env = F.avg_pool1d(env, self.downsample)
            log_env = torch.log(env + 1e-3 * env.mean(dim=-1, keepdim=True) + 1e-8)
            h = F.leaky_relu(self.convs[0]((log_env - log_env.mean(dim=-1, keepdim=True)).unsqueeze(-1)), 0.1)
        fmap = [h]
        for conv in self.convs[1:]:
            h = F.leaky_relu(conv(h), 0.1)
            fmap.append(h)
        return _san_output(self, h, san_training, flatten=True), fmap


class MultiDomainSANDiscriminator(nn.Module):
    """12-head Multi-Domain SAN discriminator: 5 MPD + 3 Compressed MRD + 3 Phase + 1 Hilbert Envelope."""

    supports_san: bool = True

    def __init__(self, sample_rate: int = 48000):
        super().__init__()
        sr = int(sample_rate)
        scale = float(sr) / 48000.0

        def _even(n: float) -> int:
            return max(64, int(round(n / 2.0)) * 2)

        mrd_sizes = [
            (_even(576 * scale), _even(144 * scale), _even(576 * scale)),
            (_even(1152 * scale), _even(288 * scale), _even(1152 * scale)),
            (_even(2304 * scale), _even(576 * scale), _even(2304 * scale)),
        ]
        phase_sizes = [
            (_even(256 * scale), _even(64 * scale), _even(256 * scale)),
            (_even(512 * scale), _even(128 * scale), _even(512 * scale)),
            (_even(1024 * scale), _even(256 * scale), _even(1024 * scale)),
        ]
        phase_min_hz = min(500.0, sr * 0.15)

        discs = [SANPeriodDisc(p, max_channels=256) for p in (2, 3, 5, 7, 11)]
        discs += [
            SANCompressedSTFTDisc(n_fft, hop, win, channels=32, first_channels=16, compression=0.3, floor=1e-3, phase=False)
            for n_fft, hop, win in mrd_sizes
        ]
        discs += [
            SANCompressedSTFTDisc(
                n_fft,
                hop,
                win,
                channels=32,
                first_channels=16,
                compression=0.3,
                floor=1e-3,
                phase=True,
                min_bin=max(1, int(math.ceil(phase_min_hz * n_fft / float(sr)))),
            )
            for n_fft, hop, win in phase_sizes
        ]
        discs.append(
            SANEnvelopeDisc(sample_rate=sr, band_edges_hz=(3000.0, 6000.0, 12000.0, 24000.0), downsample=4)
        )
        self.discs = nn.ModuleList(discs)

    @torch.no_grad()
    def normalize_san_weights(self) -> None:
        """Re-project all SANConv2d direction kernels onto the unit sphere after each D step."""
        for m in self.modules():
            if isinstance(m, SANConv2d):
                m.normalize_weight()

    def forward_single(self, x: torch.Tensor, san_training: bool = False, return_fmaps: bool = True):
        outs, fmaps_all = [], []
        for d in self.discs:
            out, fmaps = d(x, san_training=san_training)
            outs.append(out)
            if return_fmaps:
                fmaps_all.append(fmaps)
        return outs, fmaps_all

    def forward(self, y: torch.Tensor, y_hat: torch.Tensor, san_training: bool = False):
        B = y.shape[0]
        joint = torch.cat((y, y_hat), dim=0)
        y_rs, y_gs, f_rs, f_gs = [], [], [], []
        for d in self.discs:
            out, fmaps = d(joint, san_training=san_training)
            if san_training:
                y_rs.append((out[0][:B], out[1][:B]))
                y_gs.append((out[0][B:], out[1][B:]))
            else:
                y_rs.append(out[:B])
                y_gs.append(out[B:])
            f_rs.append([f[:B] for f in fmaps])
            f_gs.append([f[B:] for f in fmaps])
        return y_rs, y_gs, f_rs, f_gs
