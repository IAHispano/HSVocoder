"""Standardized vocoder evaluation metrics (HiFi-GAN / Vocos / BigVGAN / Wavehax / HSVC protocol)."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from hsvc_vocoder.mel import mel_filterbank
from hsvc_vocoder.train import _resample_audio, extract_f0_fast


def _align_waveforms(ref: np.ndarray, gen: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n = min(len(ref), len(gen))
    return ref[:n].astype(np.float32, copy=False), gen[:n].astype(np.float32, copy=False)


def compute_mr_stft_and_lsd(
    ref: np.ndarray, gen: np.ndarray, sr: int
) -> Dict[str, float]:
    """Compute Multi-Resolution STFT log-magnitude L1, spectral convergence, Mel L1, and LSD (dB)."""
    ref, gen = _align_waveforms(ref, gen)
    r_t = torch.from_numpy(ref).unsqueeze(0)
    g_t = torch.from_numpy(gen).unsqueeze(0)

    if sr >= 32000:
        cfgs = [(512, 120, 512, 48), (1024, 240, 1024, 80), (2048, 480, 2048, 128), (4096, 960, 4096, 128)]
        lsd_fft, lsd_hop = 2048, int(round(sr / 100.0))
    else:
        cfgs = [(256, 60, 256, 40), (512, 120, 512, 64), (1024, 240, 1024, 100), (2048, 480, 2048, 100)]
        lsd_fft, lsd_hop = 1024, int(round(sr / 100.0))

    sc_sum = 0.0
    mag_sum = 0.0
    mel_sum = 0.0
    lsd_db = 0.0

    for n_fft, hop, win, n_mels in cfgs:
        w = torch.hann_window(win)
        sr_c = torch.stft(r_t, n_fft, hop, win, w, center=True, return_complex=True)
        sg_c = torch.stft(g_t, n_fft, hop, win, w, center=True, return_complex=True)
        mr = torch.sqrt(sr_c.real.pow(2) + sr_c.imag.pow(2) + 1e-8)
        mg = torch.sqrt(sg_c.real.pow(2) + sg_c.imag.pow(2) + 1e-8)

        sc_sum += float((torch.norm(mr - mg, p="fro") / (torch.norm(mr, p="fro") + 1e-6)).item())
        mag_sum += float(F.l1_loss(torch.log(mr.clamp_min(1e-5)), torch.log(mg.clamp_min(1e-5))).item())

        fb = torch.from_numpy(mel_filterbank(sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=0.0, fmax=sr / 2.0)).float()
        mel_r = torch.log((fb @ mr).clamp_min(1e-5))
        mel_g = torch.log((fb @ mg).clamp_min(1e-5))
        mel_sum += float(F.l1_loss(mel_r, mel_g).item())

        if n_fft == lsd_fft:
            # Time-local Log-Spectral Distance in dB (standard BigVGAN / Wavehax metric)
            lr_db = 20.0 * torch.log10(mr.clamp_min(1e-5))
            lg_db = 20.0 * torch.log10(mg.clamp_min(1e-5))
            lsd_db = float(torch.sqrt(torch.mean((lr_db - lg_db).pow(2), dim=1)).mean().item())

    n = float(len(cfgs))
    return {
        "mr_stft_sc": sc_sum / n,
        "mr_stft_mag": mag_sum / n,
        "mel_l1": mel_sum / n,
        "lsd_db": lsd_db,
    }


def compute_pitch_and_periodicity_metrics(
    ref: np.ndarray, gen: np.ndarray, sr: int
) -> Dict[str, float]:
    """Compute F0 cents error, Pitch F1 @ 50c, V/UV F1, and Periodicity RMSE."""
    ref, gen = _align_waveforms(ref, gen)
    hop = int(round(sr / 100.0))
    f0_r, p_r = extract_f0_fast(ref, sr, hop)
    f0_g, p_g = extract_f0_fast(gen, sr, hop)
    n = min(len(f0_r), len(f0_g))
    f0_r, p_r = f0_r[:n], p_r[:n]
    f0_g, p_g = f0_g[:n], p_g[:n]

    v_r = f0_r > 1.0
    v_g = f0_g > 1.0
    tp = int(np.sum(v_r & v_g))
    fp = int(np.sum((~v_r) & v_g))
    fn = int(np.sum(v_r & (~v_g)))
    vuv_f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)

    periodicity_rmse = float(np.sqrt(np.mean((p_r - p_g) ** 2))) if n > 0 else 0.0

    both = v_r & v_g
    if np.any(both):
        cents = np.abs(1200.0 * np.log2(np.maximum(f0_g[both], 1e-3) / np.maximum(f0_r[both], 1e-3)))
        med_cents = float(np.median(cents))
        tp_50 = int(np.sum(cents <= 50.0))
        pitch_f1_50c = (2.0 * tp_50) / max(1, int(np.sum(v_r)) + int(np.sum(v_g)))
    else:
        med_cents = 0.0
        pitch_f1_50c = 1.0

    return {
        "vuv_f1": float(vuv_f1),
        "pitch_f1_50c": float(pitch_f1_50c),
        "median_cents_err": med_cents,
        "periodicity_rmse": periodicity_rmse,
    }


def compute_artifact_diagnostics(
    ref: np.ndarray, gen: np.ndarray, sr: int
) -> Dict[str, float]:
    """Compute sub-F0 buzz (dB), 200 Hz comb prominence (dB), HF clicks (>4 kHz), and silence floor (dBFS)."""
    ref, gen = _align_waveforms(ref, gen)
    hop = int(round(sr / 100.0))
    n_fft = 2048 if sr >= 32000 else 1024
    win = torch.hann_window(n_fft)

    r_t = torch.from_numpy(ref).unsqueeze(0)
    g_t = torch.from_numpy(gen).unsqueeze(0)
    pr = torch.stft(r_t, n_fft, hop, n_fft, win, center=True, return_complex=True).abs().pow(2)[0].numpy()
    pg = torch.stft(g_t, n_fft, hop, n_fft, win, center=True, return_complex=True).abs().pow(2)[0].numpy()
    freqs = np.linspace(0.0, sr / 2.0, pr.shape[0])

    f0_r, _ = extract_f0_fast(ref, sr, hop)
    T = min(pr.shape[1], len(f0_r))
    pr, pg, f0_r = pr[:, :T], pg[:, :T], f0_r[:T]

    # 1. Sub-F0 buzz ratio (energy in [60 Hz, 0.72*f0] relative to fullband voiced energy)
    sub_ratios = []
    for t in range(T):
        if f0_r[t] > 140.0:
            sub_m = (freqs >= 60.0) & (freqs <= 0.72 * f0_r[t])
            full_m = freqs >= 60.0
            if np.any(sub_m):
                r_p = float(np.sum(pg[sub_m, t])) / max(float(np.sum(pg[full_m, t])), 1e-12)
                sub_ratios.append(10.0 * math.log10(max(r_p, 1e-10)))
    sub_f0_buzz_db = float(np.mean(sub_ratios)) if sub_ratios else -60.0

    # 2. 200 Hz comb prominence (average peak-to-neighbor ratio at k * 200 Hz on voiced frames)
    voiced_idx = np.where(f0_r > 80.0)[0]
    comb_prom = 0.0
    if len(voiced_idx) > 0:
        avg_spec_db = 10.0 * np.log10(np.mean(pg[:, voiced_idx], axis=1) + 1e-12)
        proms = []
        df = freqs[1] - freqs[0]
        for k in range(2, min(15, int((sr * 0.4) // 200))):
            fc = 200.0 * k
            bi = int(round(fc / df))
            if 3 <= bi < len(avg_spec_db) - 3:
                neigh = 0.5 * (avg_spec_db[bi - 2] + avg_spec_db[bi + 2])
                proms.append(float(avg_spec_db[bi] - neigh))
        comb_prom = float(np.mean(proms)) if proms else 0.0

    # 3. High-frequency (>4 kHz) transient click count (frames jumping > 12 dB above 7-frame median)
    hf_m = freqs >= 4000.0
    hf_clicks = 0
    if np.any(hf_m) and T >= 7:
        hf_db = 10.0 * np.log10(np.mean(pg[hf_m, :], axis=0) + 1e-12)
        hf_ref_db = 10.0 * np.log10(np.mean(pr[hf_m, :], axis=0) + 1e-12)
        for t in range(3, T - 3):
            med_g = float(np.median(hf_db[t - 3 : t + 4]))
            med_r = float(np.median(hf_ref_db[t - 3 : t + 4]))
            if (hf_db[t] - med_g > 12.0) and (hf_ref_db[t] - med_r < 8.0):
                hf_clicks += 1

    # 4. Silence floor on frames where reference energy < -62 dBFS
    n_frames = len(ref) // hop
    if n_frames > 0:
        rf = ref[: n_frames * hop].reshape(n_frames, hop)
        gf = gen[: n_frames * hop].reshape(n_frames, hop)
        r_db = 20.0 * np.log10(np.sqrt(np.mean(rf ** 2, axis=1) + 1e-12) + 1e-12)
        g_db = 20.0 * np.log10(np.sqrt(np.mean(gf ** 2, axis=1) + 1e-12) + 1e-12)
        sil = r_db < -62.0
        silence_floor_db = float(np.mean(g_db[sil])) if np.any(sil) else float("nan")
    else:
        silence_floor_db = float("nan")

    return {
        "sub_f0_buzz_db": sub_f0_buzz_db,
        "comb_200hz_db": comb_prom,
        "hf_clicks": float(hf_clicks),
        "silence_floor_db": silence_floor_db,
    }


def compute_optional_perceptual_metrics(
    ref: np.ndarray, gen: np.ndarray, sr: int
) -> Dict[str, float]:
    """Compute optional PESQ (WB 16 kHz) and STOI when ``pesq`` / ``pystoi`` are installed."""
    ref, gen = _align_waveforms(ref, gen)
    out: Dict[str, float] = {}
    ref_16k = _resample_audio(ref, sr, 16000)
    gen_16k = _resample_audio(gen, sr, 16000)
    n = min(len(ref_16k), len(gen_16k))
    ref_16k, gen_16k = ref_16k[:n], gen_16k[:n]

    try:
        from pesq import pesq

        out["pesq_wb"] = float(pesq(16000, ref_16k, gen_16k, "wb"))
    except Exception:
        pass

    try:
        from pystoi import stoi

        out["stoi"] = float(stoi(ref_16k, gen_16k, 16000, extended=False))
    except Exception:
        pass

    return out


def compute_streaming_seam_ratio(
    full_wav: np.ndarray, stream_wav: np.ndarray, sr: int, chunk_frames: int = 8
) -> float:
    """Ratio of HF transient difference at chunk seams vs chunk interiors (1.0 = seamless)."""
    full_wav, stream_wav = _align_waveforms(full_wav, stream_wav)
    # First-order high-pass diff emphasizes phase/amplitude discontinuities
    diff = np.abs(np.diff(stream_wav - full_wav))
    hop = int(round(sr / 100.0))
    chunk_s = chunk_frames * hop
    if len(diff) < chunk_s * 3:
        return 1.0
    seam_vals = []
    interior_vals = []
    margin = max(8, hop // 10)
    for boundary in range(chunk_s, len(diff) - chunk_s, chunk_s):
        seam_vals.append(float(np.mean(diff[boundary - margin : boundary + margin])))
        mid = boundary - chunk_s // 2
        interior_vals.append(float(np.mean(diff[mid - margin : mid + margin])))
    return float(np.mean(seam_vals) / max(float(np.mean(interior_vals)), 1e-8))


def evaluate_pair(ref: np.ndarray, gen: np.ndarray, sr: int) -> Dict[str, float]:
    """Run the full standardized vocoder metric suite on a ``(ref, gen)`` pair."""
    metrics: Dict[str, float] = {}
    metrics.update(compute_mr_stft_and_lsd(ref, gen, sr))
    metrics.update(compute_pitch_and_periodicity_metrics(ref, gen, sr))
    metrics.update(compute_artifact_diagnostics(ref, gen, sr))
    metrics.update(compute_optional_perceptual_metrics(ref, gen, sr))
    return metrics
