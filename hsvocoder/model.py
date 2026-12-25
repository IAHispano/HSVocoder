"""Standalone HSVocoder: dual-mode (Mel-only & Mel+F0) harmonic-spectral neural vocoder."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hsvocoder.mel import MelFrontend, mel_frequencies
from hsvocoder.source import BandlimitedSourceGenerator
from hsvocoder.spectral import (
    ConvNeXtBlock1D,
    FreqCoordBlock2D,
    MelPitchHead,
    build_erb_interpolation_matrix,
    soft_headroom_limit,
    stabilize_harmonic_log_envelope,
    synthesis_artifact_gains,
    taper_excess_upper_noise,
)


@dataclass
class VocoderConfig:
    """Configuration schema for the standalone ``HSVocoder``.

    Supports arbitrary target sampling rates via constant-Hz-spacing STFT adaptation
    (default 48 kHz reference grid: 23.4375 Hz/bin, 20 ms Hann window, 5 ms decoder hop,
    10 ms Mel frontend hop).
    """

    sample_rate: int = 48000
    ref_sample_rate: int = 48000
    n_mels: int = 128
    mel_n_fft: int = 2048
    mel_win_length: int = 1920
    mel_fmin: float = 0.0
    mel_fmax: Optional[float] = None
    hop_in: int = 480
    hop_dec: int = 240
    win_dec: int = 960
    n_fft_dec: int = 2048
    n_erb_bands: int = 256
    erb_2d_bins: int = 128
    hidden_dim: int = 384
    n_enc_layers: int = 8
    n_dec_1d_layers: int = 4
    n_spec_2d_layers: int = 4
    spec_2d_channels: int = 64
    pitch_head_dim: int = 128
    pitch_head_layers: int = 3
    silence_thresh_db: float = -64.0
    silence_slope_db: float = 3.0
    nyquist_ratio: float = 0.99
    spec_2d_causal_norm: bool = True
    use_soft_limiter: bool = True

    @staticmethod
    def stft_params_for_sr(target_sr: int, ref_sr: int = 48000, ref_n_fft: int = 2048) -> Dict[str, int]:
        """Compute constant-Hz-spacing STFT parameters for any target sample rate in ``[16000, ref_sr]``.

        Notes:
            Sample rates divisible by 200 Hz (16k, 24k, 32k, 40k, 48k) yield exact integer
            10 ms / 5 ms hops; 44.1 kHz rounds ``hop_dec`` from 220.5 to 220 samples
            (~0.23% frame-rate rounding, matching HSVC's multi-rate adaptation contract).
        """
        target_sr = int(target_sr)
        if target_sr < 16000 or target_sr > ref_sr:
            raise ValueError(f"target_sr must be in [16000, {ref_sr}] Hz (got {target_sr} Hz).")
        hop_in = int(round(target_sr / 100.0))
        hop_dec = int(round(target_sr / 200.0))
        win_dec = hop_dec * 4
        n_fft_dec = int(round(float(ref_n_fft) * target_sr / float(ref_sr) / 2.0)) * 2
        return {
            "sample_rate": target_sr,
            "hop_in": hop_in,
            "hop_dec": hop_dec,
            "win_dec": win_dec,
            "n_fft_dec": n_fft_dec,
        }

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VocoderConfig":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "VocoderConfig":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


class HSVocoder(nn.Module):
    """Standalone Harmonic-Spectral Neural Vocoder.

    Operates seamlessly in two modes:
      1. **Mel-only (drop-in replacement for Vocos / HiFi-GAN / BigVGAN)**:
         ``wav = vocoder(mel)`` — predicts continuous pitch, voicing, and loudness internally
         via the built-in ``MelPitchHead`` (<0.4M params).
      2. **Mel + explicit F0 (direct competitor to Wavehax / SiFiGAN / NSF-HiFiGAN)**:
         ``wav = vocoder(mel, f0=f0_hz, vuv=vuv_prob)`` — uses exact external pitch/voicing
         for pitch-controllable singing & speech synthesis.

    Synthesizes audio via exact O(C) raised-cosine-tapered harmonic + glottal-modulated noise
    excitations shaped in the STFT domain by 256-band minimum-phase ERB harmonic filters and
    complex aperiodic noise filters, followed by polar-interleaved iSTFT and triple energy gating.
    """

    def __init__(self, config: Optional[VocoderConfig] = None):
        super().__init__()
        self.config = config or VocoderConfig()
        c = self.config
        self.n_bins_dec = c.n_fft_dec // 2 + 1
        self._ref_n_fft = int(round(float(c.n_fft_dec) * float(c.ref_sample_rate) / float(c.sample_rate) / 2.0)) * 2

        # 1. Built-in lightweight Mel-to-Pitch/VUV/Energy head (for drop-in Mel-only inference)
        self.pitch_head = MelPitchHead(
            n_mels=c.n_mels,
            hidden_dim=c.pitch_head_dim,
            n_layers=c.pitch_head_layers,
        )

        # 2. Mel spectrogram input stem + continuous prosody encoder
        self.mel_in = nn.Sequential(
            nn.Conv1d(c.n_mels, c.hidden_dim, kernel_size=7, padding=3),
            nn.SiLU(),
            nn.Conv1d(c.hidden_dim, c.hidden_dim, kernel_size=1),
        )
        self.prosody_proj = nn.Sequential(
            nn.Linear(18, c.hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(c.hidden_dim // 2, c.hidden_dim),
        )
        self.in_norm = nn.LayerNorm(c.hidden_dim, eps=1e-6)

        # 3. 100 Hz bounded-lookahead ConvNeXt-GLU encoder (20 ms lookahead)
        if c.n_enc_layers <= 6:
            enc_cfg = [(1, 1), (2, 1), (4, 0), (1, 0), (2, 0), (4, 0)][: c.n_enc_layers]
        else:
            base_cfg = [(1, 1), (2, 1), (4, 0), (8, 0), (1, 0), (2, 0), (4, 0), (8, 0)]
            enc_cfg = (base_cfg * ((c.n_enc_layers + 7) // 8))[: c.n_enc_layers]
        self.enc_blocks = nn.ModuleList(
            [
                ConvNeXtBlock1D(c.hidden_dim, kernel_size=7, dilation=d, lookahead=la)
                for d, la in enc_cfg
            ]
        )

        # 4. 200 Hz sub-frame 1D refinement (5 ms lookahead)
        dec_cfg = [(1, 1), (2, 0), (1, 0), (2, 0)][: c.n_dec_1d_layers]
        self.dec_1d_blocks = nn.ModuleList(
            [
                ConvNeXtBlock1D(c.hidden_dim, kernel_size=5, dilation=d, lookahead=la)
                for d, la in dec_cfg
            ]
        )

        # 5. Bandlimited harmonic + glottal-synchronized noise excitation and STFT/ERB bases
        self.source_gen = BandlimitedSourceGenerator(
            c.sample_rate,
            c.hop_in,
            nyquist_ratio=c.nyquist_ratio,
            ref_sample_rate=c.ref_sample_rate,
        )
        self.register_buffer("stft_window", torch.hann_window(c.win_dec), persistent=False)

        ref_win = int(round(c.ref_sample_rate / 200.0)) * 4
        W_erb_ref, W_phase_ref = build_erb_interpolation_matrix(
            c.n_erb_bands, self._ref_n_fft, ref_win, c.ref_sample_rate
        )
        self.register_buffer("W_erb", W_erb_ref[:, : self.n_bins_dec].contiguous(), persistent=False)
        self.register_buffer("W_minphase", W_phase_ref[:, : self.n_bins_dec].contiguous(), persistent=False)
        erb_out_hz = torch.from_numpy(
            mel_frequencies(n_mels=c.n_erb_bands, fmin=0.0, fmax=c.ref_sample_rate / 2.0).astype(np.float32)
        )
        self.register_buffer("erb_out_hz", erb_out_hz, persistent=False)

        # 6. Frequency-coordinate-aware 2D spectral refinement backbone
        erb_hz = mel_frequencies(n_mels=c.erb_2d_bins, fmin=0.0, fmax=c.ref_sample_rate / 2.0).astype(np.float32)
        f_lin = (erb_hz / (c.ref_sample_rate / 2.0)) * 2.0 - 1.0
        f_log = (np.log1p(erb_hz / 200.0) / np.log1p((c.ref_sample_rate / 2.0) / 200.0)) * 2.0 - 1.0
        freq_coords = torch.from_numpy(np.stack([f_lin, f_log], axis=0)).view(1, 2, c.erb_2d_bins, 1)
        self.register_buffer("freq_coords", freq_coords, persistent=False)

        self.latent_to_2d = nn.Conv1d(c.hidden_dim, c.spec_2d_channels * c.erb_2d_bins, 1)
        self.src_to_2d = nn.Conv2d(5, c.spec_2d_channels, kernel_size=3, padding=1)
        self.spec_2d_blocks = nn.ModuleList(
            [
                FreqCoordBlock2D(
                    c.spec_2d_channels,
                    k_freq=7,
                    k_time=3,
                    lookahead=(1 if i == 0 else 0),
                    causal_norm=bool(c.spec_2d_causal_norm),
                )
                for i in range(c.n_spec_2d_layers)
            ]
        )

        # 7. Dual 1D + 2D spectral filter heads (13 channels: 4 harmonic + 9 complex noise)
        self.n_out_ch = 13
        self.head_1d = nn.Conv1d(c.hidden_dim, self.n_out_ch * c.n_erb_bands, 1)
        self.head_2d = nn.Conv2d(c.spec_2d_channels, self.n_out_ch, 1)
        nn.init.zeros_(self.head_2d.weight)
        nn.init.zeros_(self.head_2d.bias)
        with torch.no_grad():
            self.head_1d.weight.mul_(0.1)
            b = self.head_1d.bias.view(self.n_out_ch, c.n_erb_bands)
            b.zero_()
            b[0, :] = -1.5  # Aligned harmonic log-gain init
            b[1, :] = -2.2  # Phase-scattered harmonic log-gain init
            b[4, :] = -3.2  # Broadband noise log-gain init
            b[7, :] = -4.2  # Cosine-modulated glottal noise init
            b[10, :] = -4.2  # Sine-modulated glottal noise init

    def build_mel_frontend(self) -> MelFrontend:
        """Instantiate an exact ``MelFrontend`` matching this vocoder's configuration."""
        c = self.config
        return MelFrontend(
            sample_rate=c.ref_sample_rate,
            n_fft=c.mel_n_fft,
            win_length=c.mel_win_length,
            hop_length=int(round(c.ref_sample_rate / 100.0)),
            n_mels=c.n_mels,
            fmin=c.mel_fmin,
            fmax=c.mel_fmax,
        )

    def compute_silence_gate(self, energy_db: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid((energy_db - self.config.silence_thresh_db) / self.config.silence_slope_db)

    def build_prosody_features(
        self,
        f0_100hz: torch.Tensor,
        vuv_conf: torch.Tensor,
        energy_db: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Construct the 18-dim continuous pitch/dynamics embedding and smooth silence gate."""
        voiced = (f0_100hz > 1.0).float()
        log_f0 = ((torch.log2(f0_100hz.clamp_min(30.0)) - math.log2(200.0)) / 2.0) * voiced
        d_log_f0 = F.pad(log_f0[:, 1:] - log_f0[:, :-1], (1, 0)) * voiced

        fourier = []
        for k in range(6):
            ang = (2.0**k * math.pi) * log_f0
            fourier.append(torch.sin(ang) * voiced)
            fourier.append(torch.cos(ang) * voiced)

        energy_norm = ((energy_db + 80.0) / 80.0).clamp(0.0, 1.0)
        d_energy = F.pad(energy_norm[:, 1:] - energy_norm[:, :-1], (1, 0))
        g_sil = self.compute_silence_gate(energy_db)

        feats = torch.stack(
            [log_f0, d_log_f0, voiced, vuv_conf.clamp(0.0, 1.0), *fourier, energy_norm, d_energy],
            dim=-1,
        )
        return feats, g_sil

    def _stft(self, wav_flat: torch.Tensor) -> torch.Tensor:
        c = self.config
        return torch.stft(
            wav_flat.float(),
            n_fft=c.n_fft_dec,
            hop_length=c.hop_dec,
            win_length=c.win_dec,
            window=self.stft_window,
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )

    def _istft(self, spec: torch.Tensor, length: int) -> torch.Tensor:
        c = self.config
        return torch.istft(
            spec,
            n_fft=c.n_fft_dec,
            hop_length=c.hop_dec,
            win_length=c.win_dec,
            window=self.stft_window,
            center=True,
            length=length,
        )

    def _shifted_harmonic_synthesis(self, excitation: torch.Tensor, response: torch.Tensor) -> torch.Tensor:
        """Filter harmonic excitation on a half-hop shifted grid using polar phase interpolation."""
        batch, channels, samples = excitation.shape
        hop = self.config.hop_dec
        offset = hop // 2
        fraction = offset / hop
        padded = F.pad(excitation, (offset, 0), mode="reflect")
        shifted = self._stft(padded.reshape(batch * channels, -1))
        shifted = shifted.reshape(batch, channels, self.n_bins_dec, -1)

        mag = response.abs()
        ph = response.angle()
        mag_between = mag[..., 1:].lerp(mag[..., :-1], fraction)
        dph = torch.remainder(ph[..., :-1] - ph[..., 1:] + math.pi, 2.0 * math.pi) - math.pi
        ph_between = ph[..., 1:] + fraction * dph
        between = torch.polar(mag_between, ph_between)

        shifted_response = torch.cat((response[..., :1], between), dim=-1)
        if shifted.shape[-1] > response.shape[-1]:
            shifted_response = torch.cat((shifted_response, response[..., -1:]), dim=-1)
        shifted_wave = self._istft((shifted * shifted_response).sum(dim=1), length=samples + offset)
        return shifted_wave[..., offset:]

    def forward(
        self,
        mel: torch.Tensor,
        f0: Optional[torch.Tensor] = None,
        vuv: Optional[torch.Tensor] = None,
        energy_db: Optional[torch.Tensor] = None,
        init_turns: Optional[torch.Tensor] = None,
        source_f0_sr: Optional[torch.Tensor] = None,
        source_noise: Optional[torch.Tensor] = None,
        noise_scale: float = 1.0,
        *,
        reduce_artifacts: bool = True,
        return_aux: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        """Synthesize audio from a 100 Hz log-Mel spectrogram (with optional explicit F0/VUV).

        Args:
            mel: Natural-log Mel spectrogram of shape ``[B, n_mels, T]``.
            f0: Optional explicit 100 Hz pitch contour in Hz, shape ``[B, T]`` (0 = unvoiced).
                If omitted, predicted internally by ``self.pitch_head``.
            vuv: Optional explicit voiced/unvoiced confidence in ``[0, 1]``, shape ``[B, T]``.
                Defaults to ``(f0 > 1.0).float()`` when ``f0`` is supplied, or predicted by ``pitch_head``.
            energy_db: Optional 100 Hz frame RMS energy in dBFS, shape ``[B, T]``.
                Defaults to calibrated ``pitch_head`` energy estimate from ``mel``.
            init_turns: Optional initial harmonic oscillator phase in turns ``[B, 1]`` for streaming.
            source_f0_sr: Optional sample-rate pitch trajectory for context-matched streaming.
            source_noise: Optional shared white noise buffer for overlap-add streaming.
            noise_scale: Scalar multiplier for the aperiodic noise branch (default: 1.0).
            reduce_artifacts: Enable inference-only harmonic stabilization, polar interleaved iSTFT,
                and sub-F0/HF noise tapers (automatically disabled during ``model.training``).
            return_aux: If True, return ``(audio, aux_dict)`` including ``end_turns`` and pitch-head outputs.

        Returns:
            ``audio`` of shape ``[B, 1, T * hop_in]``, or ``(audio, aux)`` when ``return_aux=True``.
        """
        c = self.config
        if mel.dim() != 3:
            raise ValueError(f"Expected mel of shape [B, {c.n_mels}, T], got {tuple(mel.shape)}.")
        if mel.shape[1] != c.n_mels:
            raise ValueError(f"Expected mel channel dim {c.n_mels} at axis 1, got shape {tuple(mel.shape)}.")

        B, _, T = mel.shape
        samples = T * c.hop_in

        # Always run pitch head when needed or during training (for pitch supervision).
        need_pitch_head = (f0 is None) or (energy_db is None) or self.training or return_aux
        if need_pitch_head:
            pred_f0, pred_vuv, pred_energy, pred_log_f0, pred_vuv_logits = self.pitch_head(mel)
        else:
            pred_f0 = pred_vuv = pred_energy = pred_log_f0 = pred_vuv_logits = None

        f0_used = pred_f0 if f0 is None else f0.to(device=mel.device, dtype=torch.float32)
        if vuv is not None:
            vuv_used = vuv.to(device=mel.device, dtype=torch.float32)
        elif f0 is not None:
            vuv_used = (f0_used > 1.0).float()
        else:
            vuv_used = pred_vuv
        energy_used = pred_energy if energy_db is None else energy_db.to(device=mel.device, dtype=torch.float32)

        # Fuse Mel stem and continuous prosody
        prosody, g_sil = self.build_prosody_features(f0_used, vuv_used, energy_used)
        mel_feat = self.mel_in(mel).transpose(1, 2)
        h = self.in_norm(mel_feat + self.prosody_proj(prosody.to(mel.dtype))).transpose(1, 2)

        # 100 Hz temporal encoder + 200 Hz sub-frame refinement
        for blk in self.enc_blocks:
            h = blk(h)

        T_stft = samples // c.hop_dec + 1
        h2 = F.interpolate(h, size=T_stft, mode="linear", align_corners=False)
        for blk in self.dec_1d_blocks:
            h2 = blk(h2)

        # Bandlimited harmonic & glottal-modulated noise excitations
        harm_wav, noise_wav, end_turns = self.source_gen(
            f0_used,
            vuv_used,
            g_sil,
            init_turns=init_turns,
            source_f0_sr=source_f0_sr,
            source_noise=source_noise,
        )

        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            harm_stft = self._stft(harm_wav.reshape(B * 2, samples)).view(B, 2, self.n_bins_dec, T_stft)
            noise_stft = self._stft(noise_wav.reshape(B * 3, samples)).view(B, 3, self.n_bins_dec, T_stft)
            src_mag = torch.cat(
                [
                    torch.log(harm_stft.abs().clamp_min(1e-5)),
                    torch.log(noise_stft[:, :1].abs().clamp_min(1e-5)),
                ],
                dim=1,
            )
            src_mag_ds = F.interpolate(src_mag, size=(c.erb_2d_bins, T_stft), mode="bilinear", align_corners=False)

        # 2D frequency-coordinate spectral refinement
        coords = self.freq_coords.expand(B, -1, -1, T_stft).to(h2.dtype)
        f2d = self.latent_to_2d(h2).view(B, -1, c.erb_2d_bins, T_stft)
        f2d = f2d + self.src_to_2d(torch.cat([src_mag_ds.to(h2.dtype), coords], dim=1))
        for blk2d in self.spec_2d_blocks:
            f2d = blk2d(f2d)

        out_1d = self.head_1d(h2).view(B, self.n_out_ch, c.n_erb_bands, T_stft)
        out_2d = F.interpolate(self.head_2d(f2d), size=(c.n_erb_bands, T_stft), mode="bilinear", align_corners=False)
        params_erb = (out_1d + out_2d).float()

        apply_artifact_controls = bool(reduce_artifacts) and (not self.training)
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            g_sil_stft = F.interpolate(g_sil.unsqueeze(1).float(), size=T_stft, mode="linear", align_corners=False)

            h_log_erb = params_erb[:, 0:2].clamp(-12.0, 4.5)
            if apply_artifact_controls:
                h_log_erb = stabilize_harmonic_log_envelope(h_log_erb, f0_used, self.erb_out_hz)
            h_dph_erb = torch.tanh(params_erb[:, 2:4]) * math.pi
            h_log_lin = torch.einsum("bcet,ef->bcft", h_log_erb, self.W_erb)
            h_ph_lin = (
                torch.einsum("bcet,ef->bcft", h_log_erb, self.W_minphase)
                + torch.einsum("bcet,ef->bcft", h_dph_erb, self.W_erb)
            )
            h_filt = torch.polar(torch.exp(h_log_lin), h_ph_lin)
            spec_harm = (harm_stft * h_filt).sum(dim=1)

            n_params = params_erb[:, 4:13].view(B, 3, 3, c.n_erb_bands, T_stft)
            n_log_lin = torch.einsum("bcet,ef->bcft", n_params[:, :, 0].clamp(-12.0, 4.5), self.W_erb)
            n_re = torch.einsum("bcet,ef->bcft", n_params[:, :, 1], self.W_erb)
            n_im = torch.einsum("bcet,ef->bcft", n_params[:, :, 2], self.W_erb)
            n_norm = torch.sqrt(n_re * n_re + n_im * n_im + 1e-6)
            n_mag = torch.exp(n_log_lin)
            n_filt = torch.complex(n_mag * (n_re / n_norm), n_mag * (n_im / n_norm))
            spec_noise = (noise_stft * n_filt).sum(dim=1) * float(noise_scale)

            if apply_artifact_controls:
                frequency = torch.arange(self.n_bins_dec, device=h.device, dtype=torch.float32)
                frequency = frequency.view(1, -1, 1) * (c.sample_rate / c.n_fft_dec)
                harmonic_gain, noise_gain = synthesis_artifact_gains(
                    f0_used, vuv_used, frequency, T_stft, c.sample_rate / 2.0
                )
                spec_harm = spec_harm * harmonic_gain
                spec_noise = taper_excess_upper_noise(spec_noise * noise_gain, vuv_used, frequency)
                shifted_harmonic = self._shifted_harmonic_synthesis(
                    harm_wav, h_filt * (harmonic_gain * g_sil_stft).unsqueeze(1)
                )
                spec_harm = 0.5 * spec_harm

            spec_total = (spec_harm + spec_noise) * g_sil_stft
            audio = self._istft(spec_total, length=samples)
            if apply_artifact_controls:
                audio = audio + 0.5 * shifted_harmonic
            sil_sr = F.interpolate(g_sil.unsqueeze(1).float(), size=samples, mode="linear", align_corners=False).squeeze(1)
            limited = soft_headroom_limit(audio) if c.use_soft_limiter else torch.tanh(audio)
            audio = (limited * sil_sr).unsqueeze(1)

        if not return_aux:
            return audio
        aux: Dict[str, torch.Tensor] = {
            "end_turns": end_turns,
            "f0_used": f0_used,
            "vuv_used": vuv_used,
            "energy_used": energy_used,
        }
        if pred_log_f0 is not None:
            aux["pred_f0"] = pred_f0
            aux["pred_vuv"] = pred_vuv
            aux["pred_energy_db"] = pred_energy
            aux["pred_log_f0"] = pred_log_f0
            aux["pred_vuv_logits"] = pred_vuv_logits
        return audio, aux

    def adapt_sample_rate(self, target_sr: int) -> "HSVocoder":
        """Adapt synthesis DSP buffers in-place to any output rate in ``[16000, ref_sample_rate]``."""
        target_sr = int(target_sr)
        if target_sr == self.config.sample_rate:
            return self
        device = next(self.parameters()).device
        params = VocoderConfig.stft_params_for_sr(
            target_sr, ref_sr=self.config.ref_sample_rate, ref_n_fft=self._ref_n_fft
        )
        self.config.sample_rate = params["sample_rate"]
        self.config.hop_in = params["hop_in"]
        self.config.hop_dec = params["hop_dec"]
        self.config.win_dec = params["win_dec"]
        self.config.n_fft_dec = params["n_fft_dec"]
        self.n_bins_dec = params["n_fft_dec"] // 2 + 1

        self.source_gen = BandlimitedSourceGenerator(
            self.config.sample_rate,
            self.config.hop_in,
            nyquist_ratio=self.config.nyquist_ratio,
            ref_sample_rate=self.config.ref_sample_rate,
        ).to(device)
        self.stft_window = torch.hann_window(self.config.win_dec, device=device)

        ref_win = int(round(self.config.ref_sample_rate / 200.0)) * 4
        W_erb_ref, W_phase_ref = build_erb_interpolation_matrix(
            self.config.n_erb_bands, self._ref_n_fft, ref_win, self.config.ref_sample_rate
        )
        self.W_erb = W_erb_ref[:, : self.n_bins_dec].contiguous().to(device)
        self.W_minphase = W_phase_ref[:, : self.n_bins_dec].contiguous().to(device)
        return self

    def count_parameters(self, trainable_only: bool = True) -> int:
        return sum(p.numel() for p in self.parameters() if (p.requires_grad or not trainable_only))

    def export_package(
        self,
        path: Union[str, Path],
        fp16: bool = False,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Save a self-contained ``.pth`` vocoder package."""
        weights = {}
        for k, v in self.state_dict().items():
            t = v.detach().cpu()
            if fp16 and t.is_floating_point():
                t = t.half()
            weights[k] = t
        pkg: Dict[str, Any] = {
            "architecture": "hsvocoder",
            "version": "2.0",
            "config": self.config.to_dict(),
            "weight": weights,
        }
        if metadata:
            pkg["metadata"] = metadata
        torch.save(pkg, str(path))

    @classmethod
    def from_package(
        cls,
        path: Union[str, Path],
        device: str = "cpu",
        target_sr: Optional[int] = None,
    ) -> "HSVocoder":
        """Load an eval-mode ``HSVocoder`` from a saved ``.pth`` package."""
        pkg = torch.load(str(path), map_location="cpu", weights_only=True)
        if not isinstance(pkg, dict) or pkg.get("architecture") not in ("hsvocoder", "hsvc_vocoder"):
            raise ValueError(f"Not a valid hsvocoder package: {path}")
        raw_cfg = dict(pkg["config"])
        # Preserve exact v0.1.0 behavior when loading legacy checkpoints that lacked V5 flags
        raw_cfg.setdefault("spec_2d_causal_norm", False)
        raw_cfg.setdefault("use_soft_limiter", False)
        cfg = VocoderConfig.from_dict(raw_cfg)
        model = cls(cfg)
        state = {k: v.float() if v.is_floating_point() else v for k, v in pkg["weight"].items()}
        model.load_state_dict(state, strict=True)
        model = model.to(device).eval()
        if target_sr is not None and int(target_sr) != model.config.sample_rate:
            model.adapt_sample_rate(int(target_sr))
        return model
