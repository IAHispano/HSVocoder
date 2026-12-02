"""Dual-domain Multi-Period + Multi-Resolution Hann STFT discriminator for HSVC-Vocoder."""

from __future__ import annotations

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
