"""Phase-invariant multi-resolution spectral, mel, dynamics, pitch, and GAN losses."""

from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hsvocoder.mel import mel_filterbank, mel_frequencies


def compute_10ms_log_rms(wav: torch.Tensor, hop: int = 480) -> torch.Tensor:
    """Compute per-frame 10 ms natural-log RMS loudness for dynamics matching."""
    B, _, S = wav.shape
    n_f = S // hop
    frames = wav[:, 0, : n_f * hop].view(B, n_f, hop)
    rms = torch.sqrt(frames.float().pow(2).mean(dim=-1) + 1e-10)
    return torch.log(rms.clamp_min(1e-5))


class VocoderLoss(nn.Module):
    """Composite reconstruction loss for standalone HSVocoder training.

    Combines 4-scale STFT spectral convergence & log-magnitude L1, high-frequency-boosted
    (>= 4 kHz x 1.35) multi-resolution log-Mel L1, time/frequency Mel deltas, 10 ms log-RMS
    dynamics matching, and explicit silence-floor suppression.
    """

    def __init__(self, sr: int = 48000, hop_in: int = 480):
        super().__init__()
        self.sr = int(sr)
        self.hop_in = int(hop_in)
        if self.sr >= 32000:
            self.stft_cfgs = [
                (512, max(64, hop_in // 4), 512, 48),
                (1024, max(128, hop_in // 2), 1024, 80),
                (2048, hop_in, 2048, 128),
                (4096, hop_in * 2, 4096, 128),
            ]
            self.delta_fft = 2048
        else:
            self.stft_cfgs = [
                (256, max(32, hop_in // 4), 256, 40),
                (512, max(64, hop_in // 2), 512, 64),
                (1024, hop_in, 1024, 100),
                (2048, hop_in * 2, 2048, 100),
            ]
            self.delta_fft = 1024

        for i, (n_fft, hop, win, n_mels) in enumerate(self.stft_cfgs):
            self.register_buffer(f"win_{i}", torch.hann_window(win), persistent=False)
            fb = torch.from_numpy(
                mel_filterbank(sr=self.sr, n_fft=n_fft, n_mels=n_mels, fmin=0.0, fmax=self.sr / 2.0)
            ).float()
            self.register_buffer(f"mel_{i}", fb, persistent=False)
            mel_f = mel_frequencies(n_mels=n_mels, fmin=0.0, fmax=self.sr / 2.0)
            w_hf = torch.from_numpy(np.where(mel_f >= 4000.0, 1.35, 1.0).astype(np.float32)).view(1, n_mels, 1)
            self.register_buffer(f"mel_w_{i}", w_hf, persistent=False)

    def forward(
        self, y: torch.Tensor, y_hat: torch.Tensor, energy_db: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        y_f = y.float().squeeze(1)
        yh_f = y_hat.float().squeeze(1)

        loss_mel = y_f.new_tensor(0.0)
        loss_stft_mag = y_f.new_tensor(0.0)
        loss_stft_sc = y_f.new_tensor(0.0)
        loss_delta = y_f.new_tensor(0.0)

        for i, (n_fft, hop, win, _) in enumerate(self.stft_cfgs):
            w = getattr(self, f"win_{i}")
            fb = getattr(self, f"mel_{i}")
            mw = getattr(self, f"mel_w_{i}")
            sr_c = torch.stft(y_f, n_fft, hop, win, w, center=True, return_complex=True)
            sg_c = torch.stft(yh_f, n_fft, hop, win, w, center=True, return_complex=True)

            mr = torch.sqrt(sr_c.real.pow(2) + sr_c.imag.pow(2) + 1e-7)
            mg = torch.sqrt(sg_c.real.pow(2) + sg_c.imag.pow(2) + 1e-7)

            loss_stft_sc = loss_stft_sc + torch.norm(mr - mg, p="fro") / (torch.norm(mr, p="fro") + 1e-6)
            loss_stft_mag = loss_stft_mag + F.l1_loss(
                torch.log(mr.clamp_min(1e-5)), torch.log(mg.clamp_min(1e-5))
            )

            mel_r = torch.log((fb @ mr).clamp_min(1e-5))
            mel_g = torch.log((fb @ mg).clamp_min(1e-5))
            loss_mel = loss_mel + (torch.abs(mel_r - mel_g) * mw).mean()

            if n_fft == self.delta_fft:
                dt_r = mel_r[..., 1:] - mel_r[..., :-1]
                dt_g = mel_g[..., 1:] - mel_g[..., :-1]
                df_r = mel_r[:, 1:, :] - mel_r[:, :-1, :]
                df_g = mel_g[:, 1:, :] - mel_g[:, :-1, :]
                loss_delta = F.l1_loss(dt_r, dt_g) + F.l1_loss(df_r, df_g)

        n = float(len(self.stft_cfgs))
        loss_mel = loss_mel / n
        loss_stft_mag = loss_stft_mag / n
        loss_stft_sc = loss_stft_sc / n
        loss_rms = F.l1_loss(compute_10ms_log_rms(y_hat, self.hop_in), compute_10ms_log_rms(y, self.hop_in))

        loss_sil = y_f.new_tensor(0.0)
        if energy_db is not None:
            sil_mask_100 = (energy_db < -62.0).float()
            if sil_mask_100.sum() > 0:
                sil_mask_sr = F.interpolate(
                    sil_mask_100.unsqueeze(1), size=y_f.shape[-1], mode="nearest"
                ).squeeze(1)
                loss_sil = (torch.abs(yh_f - y_f) * sil_mask_sr).sum() / sil_mask_sr.sum().clamp_min(1.0)

        return {
            "mel": loss_mel,
            "stft_mag": loss_stft_mag,
            "stft_sc": loss_stft_sc,
            "delta": loss_delta,
            "rms": loss_rms,
            "silence": loss_sil,
        }


def compute_sub_f0_noise_loss(
    y_hat: torch.Tensor,
    y_ref: torch.Tensor,
    f0_100hz: torch.Tensor,
    energy_db: torch.Tensor,
    sr: int,
    hop_in: int,
) -> torch.Tensor:
    """Penalize excess sub-fundamental noise energy (60 Hz .. 0.72 * f0) on voiced frames."""
    n_fft = 2048 if sr >= 32000 else 1024
    hop = hop_in
    win = torch.hann_window(n_fft, device=y_hat.device, dtype=torch.float32)
    sg = torch.stft(y_hat[:, 0].float(), n_fft, hop, n_fft, win, center=True, return_complex=True).abs().pow(2)
    sr_p = torch.stft(y_ref[:, 0].float(), n_fft, hop, n_fft, win, center=True, return_complex=True).abs().pow(2)
    T = min(sg.shape[-1], f0_100hz.shape[-1])
    sg, sr_p = sg[..., :T], sr_p[..., :T]
    f0_t = f0_100hz[:, :T].float()
    e_t = energy_db[:, :T].float()

    voiced_high = (f0_t > 220.0) & (e_t > -50.0)
    if not voiced_high.any():
        return y_hat.new_tensor(0.0)

    freqs = torch.linspace(0.0, sr / 2.0, n_fft // 2 + 1, device=y_hat.device, dtype=torch.float32).view(1, -1, 1)
    sub_mask = (freqs >= 60.0) & (freqs <= (0.72 * f0_t).unsqueeze(1)) & voiced_high.unsqueeze(1)
    if not sub_mask.any():
        return y_hat.new_tensor(0.0)

    sub_g = torch.log(sg.clamp_min(1e-10))
    sub_r = torch.log(sr_p.clamp_min(1e-10))
    excess = F.relu(sub_g - sub_r - 0.35)
    return (excess * sub_mask.float()).sum() / sub_mask.float().sum().clamp_min(1.0)


def pitch_head_loss(
    pred_log_f0: torch.Tensor,
    pred_vuv_logits: torch.Tensor,
    pred_energy_db: torch.Tensor,
    target_f0_hz: torch.Tensor,
    target_energy_db: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Supervise the built-in ``MelPitchHead`` on voiced log2-F0, VUV BCE, and 10 ms dBFS energy."""
    voiced = (target_f0_hz > 1.0).float()
    target_log_f0 = (torch.log2(target_f0_hz.clamp_min(35.0)) - math.log2(200.0)) / 2.0
    if voiced.sum() > 0:
        loss_f0 = (torch.abs(pred_log_f0 - target_log_f0) * voiced).sum() / voiced.sum().clamp_min(1.0)
    else:
        loss_f0 = pred_log_f0.new_tensor(0.0)
    loss_vuv = F.binary_cross_entropy_with_logits(pred_vuv_logits, voiced)
    loss_energy = F.smooth_l1_loss(pred_energy_db / 20.0, target_energy_db / 20.0)
    return {
        "pitch_f0": loss_f0,
        "pitch_vuv": loss_vuv,
        "pitch_energy": loss_energy,
        "pitch_total": 4.0 * loss_f0 + 1.0 * loss_vuv + 0.5 * loss_energy,
    }


def feature_loss(fmap_r, fmap_g) -> torch.Tensor:
    """L1 feature-matching loss between real and generated discriminator feature maps."""
    return 2.0 * sum(
        torch.mean(torch.abs(rl - gl))
        for dr, dg in zip(fmap_r, fmap_g)
        for rl, gl in zip(dr, dg)
    )


def discriminator_loss(disc_real_outputs, disc_generated_outputs):
    """LS-GAN discriminator loss."""
    loss = disc_real_outputs[0].new_tensor(0.0)
    r_losses = []
    g_losses = []
    for dr, dg in zip(disc_real_outputs, disc_generated_outputs):
        r_loss = torch.mean((1.0 - dr.float()) ** 2)
        g_loss = torch.mean(dg.float() ** 2)
        loss = loss + r_loss + g_loss
        r_losses.append(r_loss.item())
        g_losses.append(g_loss.item())
    return loss, r_losses, g_losses


def generator_loss(disc_outputs):
    """LS-GAN generator adversarial loss."""
    loss = disc_outputs[0].new_tensor(0.0)
    gen_losses = []
    for dg in disc_outputs:
        l = torch.mean((1.0 - dg.float()) ** 2)
        loss = loss + l
        gen_losses.append(l.item())
    return loss, gen_losses


class SubbandEnvelopeLoss(nn.Module):
    """High-band Hilbert analytic-envelope modulation spectrum loss (HSVC V5 parity)."""

    def __init__(
        self,
        sample_rate: int = 48000,
        band_edges=(3000.0, 6000.0, 10000.0, 16000.0),
        fft_size: int = 2048,
        hop: int = 512,
        max_hz: float = 1500.0,
    ):
        super().__init__()
        self.sample_rate = int(sample_rate)
        nyq = float(sample_rate) / 2.0
        edges = []
        for hz in band_edges:
            v = min(float(hz), nyq)
            if not edges or v > edges[-1] + 50.0:
                edges.append(v)
        self.edges = edges
        self.fft_size = int(fft_size)
        self.hop = int(hop)
        self.bins = max(2, int(max_hz * self.fft_size / float(sample_rate)) + 1)
        win = torch.hann_window(self.fft_size)
        self.register_buffer("window", win / win.sum(), persistent=False)

    def _envelopes(self, x: torch.Tensor):
        length = x.shape[-1]
        spec = torch.fft.rfft(x)
        freqs = torch.fft.rfftfreq(length, 1.0 / float(self.sample_rate), device=x.device)
        masks = torch.stack([(freqs >= lo) & (freqs < hi) for lo, hi in zip(self.edges[:-1], self.edges[1:])])
        one_sided = spec.unsqueeze(1) * masks
        analytic = torch.fft.ifft(F.pad(one_sided, (0, length - one_sided.shape[-1])), n=length) * 2.0
        env = (analytic.real.square() + analytic.imag.square() + 1e-12).sqrt()
        mean = env.mean(dim=-1, keepdim=True)
        return env / mean.clamp_min(1e-5), mean

    def forward(self, y_hat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if len(self.edges) < 2 or y.shape[-1] < self.fft_size:
            return y_hat.new_tensor(0.0)
        with torch.amp.autocast(device_type=y.device.type, enabled=False):
            batch = y.shape[0]
            envs, means = self._envelopes(torch.cat((y_hat, y), dim=0).squeeze(1).float())
            bands = envs.shape[1]
            spec = torch.stft(
                (envs - 1.0).flatten(0, 1),
                self.fft_size,
                self.hop,
                window=self.window,
                return_complex=True,
            )[:, : self.bins]
            power = torch.log((spec.real.square() + spec.imag.square()).mean(dim=-1) + 1e-6).view(2, batch, bands, -1)
            audible = (means[batch:] > 1e-4).to(power.dtype)
            diff = (power[0] - power[1]).abs().mean(dim=-1, keepdim=True) * audible
            return diff.sum() / audible.sum().clamp_min(1.0)


def bigvsan_discriminator_loss(disc_real_outputs, disc_generated_outputs):
    """BigVSAN discriminator loss normalized across SAN heads (arXiv:2301.12811)."""
    loss_real = 0.0
    loss_fake = 0.0
    r_losses = []
    g_losses = []
    n = max(1, len(disc_real_outputs))
    for (real_fun, real_dir), (fake_fun, fake_dir) in zip(disc_real_outputs, disc_generated_outputs):
        r_l = torch.mean(F.softplus(1.0 - real_fun.float()).square()) + torch.mean(
            F.softplus(1.0 - real_dir.float()).square()
        )
        g_l = torch.mean(F.softplus(fake_fun.float()).square()) - torch.mean(
            F.softplus(1.0 - fake_dir.float()).square()
        )
        loss_real = loss_real + r_l
        loss_fake = loss_fake + g_l
        r_losses.append(float(r_l.item()))
        g_losses.append(float(g_l.item()))
    return (loss_real + loss_fake) / float(n), r_losses, g_losses


def bigvsan_generator_loss(disc_outputs):
    """BigVSAN generator softplus loss normalized across SAN heads."""
    loss = 0.0
    gen_losses = []
    n = max(1, len(disc_outputs))
    for dg in disc_outputs:
        if isinstance(dg, (list, tuple)):
            dg = dg[0]
        l = torch.mean(F.softplus(1.0 - dg.float()).square())
        loss = loss + l
        gen_losses.append(float(l.item()))
    return loss / float(n), gen_losses


def relative_feature_loss(fmap_r, fmap_g):
    """Scale-invariant relative L1 feature matching across discriminator layers."""
    total = 0.0
    n_heads = max(1, len(fmap_r))
    for dr, dg in zip(fmap_r, fmap_g):
        for rl, gl in zip(dr, dg):
            rl_f = rl.float()
            err = torch.mean(torch.abs(rl_f - gl.float()))
            total = total + err / (rl_f.abs().mean().detach() + 1e-6)
    return 2.0 * total / float(n_heads)
