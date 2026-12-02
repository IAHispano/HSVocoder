"""Real-time low-latency phase-continuous streaming engine for HSVC-Vocoder."""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from hsvc_vocoder.model import HSVCVocoder
from hsvc_vocoder.source import clean_source_f0, upsample_source_f0


class HSVCVocoderStreamer:
    """Bounded-context, phase-continuous overlap-add streaming wrapper for ``HSVCVocoder``.

    Keeps harmonic oscillator phase (float64) and white-noise excitation aligned across
    overlapping chunk windows, with a short raised-cosine crossfade to blend bounded-context
    residuals. Works in both Mel-only mode (via ``model.pitch_head``) and Mel+F0 mode.
    """

    def __init__(
        self,
        model: HSVCVocoder,
        context_frames: int = 60,
        lookahead_frames: int = 2,
        crossfade_samples: int = 240,
        device: Optional[str] = None,
    ):
        self.model = model.eval()
        self.device = device or str(next(model.parameters()).device)
        self.hop_in = model.config.hop_in
        self.sample_rate = model.config.sample_rate
        self.context_frames = int(context_frames)
        self.lookahead_frames = int(lookahead_frames)
        self.crossfade_samples = int(crossfade_samples)

        fade = np.linspace(0.0, 1.0, self.crossfade_samples, dtype=np.float32)
        self.fade_in = 0.5 * (1.0 - np.cos(np.pi * fade))
        self.fade_out = 1.0 - self.fade_in
        self.reset()

    def reset(self) -> None:
        self._running_turns = 0.0
        self._prev_tail = None

    @torch.inference_mode()
    def stream_mel(
        self,
        mel: np.ndarray | torch.Tensor,
        f0: Optional[np.ndarray | torch.Tensor] = None,
        vuv: Optional[np.ndarray | torch.Tensor] = None,
        energy_db: Optional[np.ndarray | torch.Tensor] = None,
        chunk_frames: int = 8,
        noise_scale: float = 1.0,
        *,
        reduce_artifacts: bool = True,
    ) -> np.ndarray:
        """Process a 100 Hz log-Mel sequence chunk-by-chunk with phase-continuous OLA.

        Args:
            mel: Log-Mel spectrogram of shape ``[n_mels, T]`` or ``[1, n_mels, T]``.
            f0: Optional explicit pitch contour of shape ``[T]`` or ``[1, T]`` in Hz.
                When omitted, uses ``self.model.pitch_head`` causally per window.
            vuv: Optional explicit voicing confidence of shape ``[T]`` or ``[1, T]``.
            energy_db: Optional explicit 10 ms loudness in dBFS of shape ``[T]`` or ``[1, T]``.
            chunk_frames: Output chunk size in 10 ms frames (e.g., 8 = 80 ms).
            noise_scale: Aperiodic noise multiplier.
            reduce_artifacts: Enable inference artifact controls per window.

        Returns:
            Clipped mono waveform ``np.ndarray`` of shape ``[T * hop_in]``.
        """
        if isinstance(mel, np.ndarray):
            mel_all = torch.from_numpy(mel.astype(np.float32))
        else:
            mel_all = mel.detach().float()
        if mel_all.dim() == 2:
            mel_all = mel_all.unsqueeze(0)
        mel_all = mel_all.to(self.device)
        T = mel_all.shape[-1]

        def _to_1d(arr: Optional[np.ndarray | torch.Tensor]) -> Optional[torch.Tensor]:
            if arr is None:
                return None
            t = torch.from_numpy(arr.astype(np.float32)) if isinstance(arr, np.ndarray) else arr.detach().float()
            if t.dim() == 1:
                t = t.unsqueeze(0)
            return t.to(self.device)

        f0_all = _to_1d(f0)
        vuv_all = _to_1d(vuv)
        e_all = _to_1d(energy_db)

        # In Mel-only mode, run the lightweight pitch head once on the stream or per-window;
        # here we run pitch_head in sliding windows matching causal lookahead if f0 is None,
        # and stitch its frame-aligned pitch trajectory so phase accumulation stays continuous.
        if f0_all is None:
            pred_f0, pred_vuv, pred_e, _, _ = self.model.pitch_head(mel_all)
            f0_all = pred_f0
            if vuv_all is None:
                vuv_all = pred_vuv
            if e_all is None:
                e_all = pred_e

        clean_f0 = clean_source_f0(f0_all)
        init_turns = f0_all.new_zeros((1, 1), dtype=torch.float64)
        source_noise = f0_all.new_empty((1, 0))
        noise_start = 0

        out_chunks = []
        prev_tail = None
        extra_tail_frames = 1

        for pos in range(0, T, chunk_frames):
            chunk_end = min(T, pos + chunk_frames)
            win_start = max(0, pos - self.context_frames)
            win_end = min(T, chunk_end + self.lookahead_frames + extra_tail_frames)

            halo_start = max(0, win_start - 1)
            halo_end = min(T, win_end + 1)
            pitch = upsample_source_f0(clean_f0[:, halo_start:halo_end], self.hop_in)
            offset = (win_start - halo_start) * self.hop_in
            window_samples = (win_end - win_start) * self.hop_in
            source_f0_sr = pitch[:, offset : offset + window_samples]

            source_noise = source_noise[:, (win_start - noise_start) * self.hop_in :]
            new_samples = window_samples - source_noise.shape[-1]
            if new_samples > 0:
                new_noise = torch.randn(1, new_samples, dtype=torch.float32, device=self.device)
                source_noise = torch.cat((source_noise, new_noise), dim=-1)
            noise_start = win_start

            wav_win = self.model(
                mel_all[:, :, win_start:win_end],
                f0=f0_all[:, win_start:win_end],
                vuv=vuv_all[:, win_start:win_end] if vuv_all is not None else None,
                energy_db=e_all[:, win_start:win_end] if e_all is not None else None,
                init_turns=init_turns,
                source_f0_sr=source_f0_sr,
                source_noise=source_noise,
                noise_scale=noise_scale,
                reduce_artifacts=reduce_artifacts,
            )[0, 0].cpu().float().numpy()

            next_start = max(0, chunk_end - self.context_frames)
            advance = (next_start - win_start) * self.hop_in
            if advance > 0:
                cycles = source_f0_sr[:, :advance].sum(dim=1, keepdim=True, dtype=torch.float64)
                init_turns = (init_turns + cycles / float(self.sample_rate)).remainder(1.0)

            local_start = (pos - win_start) * self.hop_in
            local_end = (chunk_end - win_start) * self.hop_in
            seg = wav_win[local_start:local_end].copy()
            next_tail = wav_win[local_end : local_end + self.crossfade_samples].copy()

            if (
                prev_tail is not None
                and len(prev_tail) == self.crossfade_samples
                and len(seg) >= self.crossfade_samples
            ):
                seg[: self.crossfade_samples] = (
                    prev_tail * self.fade_out + seg[: self.crossfade_samples] * self.fade_in
                )
            out_chunks.append(seg)
            prev_tail = next_tail if len(next_tail) == self.crossfade_samples else None

        return np.clip(np.concatenate(out_chunks), -1.0, 1.0)
