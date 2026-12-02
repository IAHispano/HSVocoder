"""Slaney Mel filterbank and differentiable PyTorch Mel spectrogram frontend."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
import torch.nn as nn


def _hz_to_mel_slaney(frequencies: np.ndarray | float) -> np.ndarray:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    freqs = np.asarray(frequencies, dtype=np.float64)
    mels = freqs / f_sp
    return np.where(
        freqs >= min_log_hz,
        min_log_mel + np.log(np.maximum(freqs, min_log_hz) / min_log_hz) / logstep,
        mels,
    )


def _mel_to_hz_slaney(mels: np.ndarray | float) -> np.ndarray:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    mels_arr = np.asarray(mels, dtype=np.float64)
    freqs = f_sp * mels_arr
    return np.where(
        mels_arr >= min_log_mel,
        min_log_hz * np.exp(logstep * (mels_arr - min_log_mel)),
        freqs,
    )


def mel_frequencies(n_mels: int = 128, fmin: float = 0.0, fmax: float = 24000.0) -> np.ndarray:
    """Compute Slaney-scale Mel center frequencies in Hz (librosa-compatible)."""
    min_mel = float(_hz_to_mel_slaney(fmin))
    max_mel = float(_hz_to_mel_slaney(fmax))
    mels = np.linspace(min_mel, max_mel, int(n_mels), dtype=np.float64)
    return _mel_to_hz_slaney(mels)


def mel_filterbank(
    sr: int,
    n_fft: int,
    n_mels: int = 128,
    fmin: float = 0.0,
    fmax: Optional[float] = None,
) -> np.ndarray:
    """Build a Slaney-normalized triangular Mel filterbank of shape ``[n_mels, n_fft // 2 + 1]``."""
    if fmax is None:
        fmax = float(sr) / 2.0
    weights = np.zeros((int(n_mels), 1 + int(n_fft) // 2), dtype=np.float32)
    fftfreqs = np.fft.rfftfreq(n=int(n_fft), d=1.0 / float(sr))
    mel_f = mel_frequencies(int(n_mels) + 2, fmin=float(fmin), fmax=float(fmax))
    fdiff = np.diff(mel_f)
    ramps = np.subtract.outer(mel_f, fftfreqs)
    for i in range(int(n_mels)):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))
    enorm = 2.0 / (mel_f[2 : int(n_mels) + 2] - mel_f[: int(n_mels)])
    weights *= enorm[:, np.newaxis]
    return weights


class MelFrontend(nn.Module):
    """Exact 100 Hz log-Mel spectrogram and frame energy extractor.

    Produces aligned ``[B, n_mels, T]`` natural-log Mel spectrograms and ``[B, T]``
    10 ms dBFS loudness envelopes compatible with ``HSVCVocoder``.
    """

    def __init__(
        self,
        sample_rate: int = 48000,
        n_fft: int = 2048,
        win_length: int = 1920,
        hop_length: int = 480,
        n_mels: int = 128,
        fmin: float = 0.0,
        fmax: Optional[float] = None,
    ):
        super().__init__()
        self.sample_rate = int(sample_rate)
        self.n_fft = int(n_fft)
        self.win_length = int(win_length)
        self.hop_length = int(hop_length)
        self.n_mels = int(n_mels)
        self.fmin = float(fmin)
        self.fmax = float(fmax) if fmax is not None else float(sample_rate) / 2.0
        self.register_buffer("window", torch.hann_window(self.win_length), persistent=False)
        fb = torch.from_numpy(
            mel_filterbank(
                sr=self.sample_rate,
                n_fft=self.n_fft,
                n_mels=self.n_mels,
                fmin=self.fmin,
                fmax=self.fmax,
            )
        ).float()
        self.register_buffer("mel_fb", fb, persistent=False)

    @torch.no_grad()
    def forward(self, wav: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract ``(log_mel [B, n_mels, T], energy_db [B, T])`` from ``[B, Samples]`` or ``[B, 1, Samples]``."""
        if wav.dim() == 3:
            wav = wav.squeeze(1)
        elif wav.dim() == 1:
            wav = wav.unsqueeze(0)
        wav_f = wav.float()
        n_frames = max(1, wav_f.shape[-1] // self.hop_length)
        trimmed = wav_f[:, : n_frames * self.hop_length]

        stft = torch.stft(
            trimmed,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )
        mag = torch.sqrt(stft.real.pow(2) + stft.imag.pow(2) + 1e-9)[..., :n_frames]
        log_mel = torch.log((self.mel_fb @ mag).clamp_min(1e-5))

        frames = trimmed.view(trimmed.shape[0], n_frames, self.hop_length)
        rms = torch.sqrt(frames.pow(2).mean(dim=-1) + 1e-12)
        energy_db = 20.0 * torch.log10(rms.clamp_min(1e-6))
        return log_mel, energy_db
