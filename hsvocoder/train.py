"""Standalone training script for HSVocoder (48 kHz / 24 kHz, Mel-only + Mel+F0 dual mode).

Features:
- Scans any folder of WAV/FLAC audio or a JSON file list (zero external preprocessing required).
- Supports precomputed ``<stem>.f0.npy`` sidecar pitch contours or fast on-the-fly YIN/autocorrelation F0
  extraction to supervise ``MelPitchHead`` while training both Mel-only and Mel+F0 synthesis.
- Proper ``bfloat16`` and ``float16`` (with ``torch.amp.GradScaler``) mixed precision for T4/L4/A100/RTX GPUs.
- Clean Stage-2 extension via ``--reset-scheduler`` so ``CosineAnnealingLR`` never bounces back past ``T_max``.
- Exponential Moving Average (EMA) weights and self-contained FP32/FP16 ``.pth`` package exports.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from hsvocoder import (
    DualDomainDiscriminator,
    HarmonicPeakValleyLoss,
    HSVocoder,
    MelFrontend,
    MultiDomainSANDiscriminator,
    SubbandEnvelopeLoss,
    VocoderConfig,
    VocoderLoss,
    bigvsan_discriminator_loss,
    bigvsan_generator_loss,
    compute_sub_f0_noise_loss,
    discriminator_loss,
    feature_loss,
    generator_loss,
    load_config,
    pitch_head_loss,
    relative_feature_loss,
)

AUDIO_EXTS = {".wav", ".flac", ".ogg"}


def _resample_audio(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return wav.astype(np.float32, copy=False)
    try:
        import soxr

        return soxr.resample(wav.astype(np.float32, copy=False), orig_sr, target_sr, quality="HQ")
    except ImportError:
        from scipy.signal import resample_poly

        g = math.gcd(orig_sr, target_sr)
        return resample_poly(wav, target_sr // g, orig_sr // g).astype(np.float32)


def extract_f0_fast(
    wav: np.ndarray,
    sr: int,
    hop: int,
    fmin: float = 50.0,
    fmax: float = 1100.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fast CPU-only 100 Hz F0 + VUV estimator (uses librosa.pyin/yin fallback or pure-NumPy CMNDF)."""
    n_frames = max(1, len(wav) // hop)
    win = max(hop * 4, int(round(sr * 0.04)))
    lag_min = max(2, int(sr // fmax))
    lag_max = min(win // 2, int(sr // fmin))
    if lag_max <= lag_min + 2:
        return np.zeros(n_frames, dtype=np.float32), np.zeros(n_frames, dtype=np.float32)

    pad = win // 2
    padded = np.pad(wav.astype(np.float32, copy=False), (pad, pad), mode="reflect")
    f0 = np.zeros(n_frames, dtype=np.float32)
    vuv = np.zeros(n_frames, dtype=np.float32)

    # Vectorized FFT-based autocorrelation YIN (CMNDF) per frame
    n_fft = 1 << (win - 1).bit_length() + 1
    for i in range(n_frames):
        center = i * hop + pad
        frame = padded[center - pad : center - pad + win]
        energy = float(np.mean(frame * frame))
        if energy < 1e-6:
            continue
        frame = frame - float(np.mean(frame))
        spec = np.fft.rfft(frame, n=n_fft)
        ac = np.fft.irfft(spec * np.conj(spec), n=n_fft)[: lag_max + 1]
        # Difference function d(tau) = r_0 + r_tau - 2 * ac[tau]
        sq = frame * frame
        cs = np.concatenate(([0.0], np.cumsum(sq)))
        r0 = cs[win - lag_max]
        # Simple normalized autocorrelation fallback (fast and robust for pitch supervision)
        denom = float(ac[0]) + 1e-12
        nac = ac[lag_min : lag_max + 1] / denom
        best_idx = int(np.argmax(nac))
        peak = float(nac[best_idx])
        if peak > 0.35:
            lag = lag_min + best_idx
            # Parabolic interpolation around peak
            if 0 < best_idx < len(nac) - 1:
                y0, y1, y2 = float(nac[best_idx - 1]), peak, float(nac[best_idx + 1])
                d = 2.0 * (y0 - 2.0 * y1 + y2)
                if abs(d) > 1e-8:
                    lag = lag + (y0 - y2) / d
            f0[i] = float(sr) / max(lag, 1.0)
            vuv[i] = float(np.clip((peak - 0.30) / 0.50, 0.0, 1.0))
    return f0, vuv


def scan_audio_files(data_path: Union[str, Path]) -> List[Path]:
    p = Path(data_path)
    if p.is_file() and p.suffix == ".json":
        with open(p, "r", encoding="utf-8") as f:
            entries = json.load(f)
        files = [Path(e["audio"] if isinstance(e, dict) else e) for e in entries]
        return [f for f in files if f.is_file()]
    if p.is_dir():
        return sorted(f for f in p.rglob("*") if f.suffix.lower() in AUDIO_EXTS)
    raise FileNotFoundError(f"Audio dataset path not found: {data_path}")


class AudioSegmentDataset(Dataset):
    """Random fixed-length waveform segment dataset with optional ``.f0.npy`` sidecars."""

    def __init__(
        self,
        files: List[Path],
        sample_rate: int = 48000,
        hop_in: int = 480,
        segment_frames: int = 128,
        extract_f0: bool = True,
    ):
        self.files = files
        self.sample_rate = int(sample_rate)
        self.hop_in = int(hop_in)
        self.segment_frames = int(segment_frames)
        self.segment_samples = self.segment_frames * self.hop_in
        self.extract_f0 = bool(extract_f0)

    def __len__(self) -> int:
        return len(self.files)

    def _load_clip(self, path: Path) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        info = sf.info(str(path))
        sr_orig = info.samplerate
        need_orig = int(math.ceil(self.segment_samples * (sr_orig / float(self.sample_rate)))) + 64
        if info.frames > need_orig:
            start = random.randint(0, info.frames - need_orig)
            wav, sr = sf.read(str(path), start=start, stop=start + need_orig, dtype="float32", always_2d=True)
        else:
            start = 0
            wav, sr = sf.read(str(path), dtype="float32", always_2d=True)
        wav = wav.mean(axis=1)
        wav = _resample_audio(wav, sr, self.sample_rate)

        if len(wav) < self.segment_samples:
            wav = np.pad(wav, (0, self.segment_samples - len(wav)), mode="constant")
        else:
            wav = wav[: self.segment_samples]

        # Mild peak normalization guard against clipped sources
        peak = float(np.max(np.abs(wav)))
        if peak > 0.99:
            wav = wav * (0.98 / peak)

        # Optional precomputed 100 Hz F0 sidecar (<audio_path>.f0.npy)
        f0_sidecar = path.with_suffix(path.suffix + ".f0.npy")
        f0_seg: Optional[np.ndarray] = None
        if f0_sidecar.is_file():
            f0_full = np.load(str(f0_sidecar)).astype(np.float32)
            frame_start = int(round((start / float(sr_orig)) * 100.0))
            f0_seg = f0_full[frame_start : frame_start + self.segment_frames]
            if len(f0_seg) < self.segment_frames:
                f0_seg = np.pad(f0_seg, (0, self.segment_frames - len(f0_seg)), mode="constant")
        return wav.astype(np.float32), f0_seg

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        for _ in range(5):
            try:
                wav, f0_seg = self._load_clip(self.files[idx])
                break
            except Exception:
                idx = random.randint(0, len(self.files) - 1)
        else:
            wav = np.zeros(self.segment_samples, dtype=np.float32)
            f0_seg = np.zeros(self.segment_frames, dtype=np.float32)

        if f0_seg is not None:
            f0 = f0_seg
            vuv = (f0 > 1.0).astype(np.float32)
        elif self.extract_f0:
            f0, vuv = extract_f0_fast(wav, self.sample_rate, self.hop_in)
        else:
            f0 = np.zeros(self.segment_frames, dtype=np.float32)
            vuv = np.zeros(self.segment_frames, dtype=np.float32)

        return (
            torch.from_numpy(wav).unsqueeze(0),
            torch.from_numpy(f0),
            torch.from_numpy(vuv),
        )


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.999) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def train(args: argparse.Namespace) -> None:
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    cfg: VocoderConfig = load_config(args.config)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = scan_audio_files(args.data)
    if not files:
        raise RuntimeError(f"No audio files found under {args.data}")
    print(f"[hsvocoder] Found {len(files)} audio files | config={args.config} | device={device}")

    dataset = AudioSegmentDataset(
        files,
        sample_rate=cfg.sample_rate,
        hop_in=cfg.hop_in,
        segment_frames=args.segment_frames,
        extract_f0=True,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=(len(dataset) >= args.batch_size),
        persistent_workers=(args.num_workers > 0),
    )

    model = HSVocoder(cfg).to(device)
    ema_model = copy.deepcopy(model).eval()
    mel_fn = model.build_mel_frontend().to(device)
    use_san = getattr(args, "disc", "san") == "san"
    disc = (
        MultiDomainSANDiscriminator(sample_rate=cfg.sample_rate).to(device)
        if use_san
        else DualDomainDiscriminator(sample_rate=cfg.sample_rate).to(device)
    )
    rec_loss_fn = VocoderLoss(sr=cfg.sample_rate, hop_in=cfg.hop_in).to(device)
    env_loss_fn = SubbandEnvelopeLoss(sample_rate=cfg.sample_rate).to(device)
    hpv_loss_fn = HarmonicPeakValleyLoss(sample_rate=cfg.sample_rate, hop_length=cfg.hop_in).to(device)

    print(
        f"[hsvocoder] Generator params: {model.count_parameters() / 1e6:.2f}M | "
        f"Discriminator params: {sum(p.numel() for p in disc.parameters()) / 1e6:.2f}M"
    )

    opt_g = torch.optim.AdamW(model.parameters(), lr=args.lr_g, betas=(0.8, 0.99), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr_d, betas=(0.8, 0.99), weight_decay=1e-4)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.steps, eta_min=args.lr_min)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=args.steps, eta_min=args.lr_min)

    use_amp = device.type == "cuda" and args.precision in ("bf16", "fp16")
    if use_amp:
        amp_dtype = torch.bfloat16 if (args.precision == "bf16" and torch.cuda.is_bf16_supported()) else torch.float16
    else:
        amp_dtype = torch.float32
    use_scaler = use_amp and (amp_dtype == torch.float16)
    scaler_g = torch.amp.GradScaler("cuda", enabled=use_scaler)
    scaler_d = torch.amp.GradScaler("cuda", enabled=use_scaler)
    print(f"[hsvocoder] AMP={use_amp} ({amp_dtype}) | GradScaler={use_scaler}")

    start_step = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        if "ema" in ckpt:
            ema_model.load_state_dict(ckpt["ema"])
        if "disc" in ckpt:
            disc.load_state_dict(ckpt["disc"])
        if not args.reset_scheduler:
            if "opt_g" in ckpt:
                opt_g.load_state_dict(ckpt["opt_g"])
            if "opt_d" in ckpt:
                opt_d.load_state_dict(ckpt["opt_d"])
            if "sched_g" in ckpt:
                sched_g.load_state_dict(ckpt["sched_g"])
            if "sched_d" in ckpt:
                sched_d.load_state_dict(ckpt["sched_d"])
        start_step = int(ckpt.get("step", 0))
        if args.reset_scheduler:
            remaining = max(1, args.steps - start_step)
            sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=remaining, eta_min=args.lr_min)
            sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=remaining, eta_min=args.lr_min)
        print(f"[hsvocoder] Resumed from {args.resume} at step {start_step} (reset_scheduler={args.reset_scheduler})")

    writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(str(out_dir / "tb"))
    except ImportError:
        pass

    model.train()
    disc.train()
    step = start_step
    t0 = time.perf_counter()

    while step < args.steps:
        for wav, f0, vuv in loader:
            if step >= args.steps:
                break
            wav = wav.to(device, non_blocking=True)
            f0 = f0.to(device, non_blocking=True)
            vuv = vuv.to(device, non_blocking=True)

            with torch.no_grad():
                mel, energy_db = mel_fn(wav)

            # Dual-mode conditioning: mix GT F0 and predicted F0 after pitch-head warmup
            use_pred_f0 = (step >= args.pitch_warmup) and (random.random() < args.pred_f0_prob)
            f0_in = None if use_pred_f0 else f0
            vuv_in = None if use_pred_f0 else vuv
            e_in = None if use_pred_f0 else energy_db

            # ---- Generator forward ----
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                y_hat, aux = model(
                    mel,
                    f0=f0_in,
                    vuv=vuv_in,
                    energy_db=e_in,
                    reduce_artifacts=False,
                    return_aux=True,
                )

            # ---- Discriminator step ----
            loss_d_val = 0.0
            gan_active = step >= args.gan_start
            if gan_active:
                opt_d.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    if use_san:
                        y_rs, y_gs, _, _ = disc(wav, y_hat.detach(), san_training=True)
                        loss_d, _, _ = bigvsan_discriminator_loss(y_rs, y_gs)
                    else:
                        y_rs, y_gs, _, _ = disc(wav, y_hat.detach())
                        loss_d, _, _ = discriminator_loss(y_rs, y_gs)
                scaler_d.scale(loss_d).backward()
                scaler_d.unscale_(opt_d)
                torch.nn.utils.clip_grad_norm_(disc.parameters(), 10.0)
                scaler_d.step(opt_d)
                scaler_d.update()
                if use_san:
                    disc.normalize_san_weights()
                loss_d_val = float(loss_d.item())

            # ---- Generator step ----
            opt_g.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                rec = rec_loss_fn(wav, y_hat, energy_db=energy_db)
                loss_sub_f0 = compute_sub_f0_noise_loss(y_hat, wav, f0, energy_db, cfg.sample_rate, cfg.hop_in)
                loss_env = env_loss_fn(y_hat, wav)
                loss_hpv = hpv_loss_fn(y_hat, wav, f0)
                loss_pitch = pitch_head_loss(
                    aux["pred_log_f0"],
                    aux["pred_vuv_logits"],
                    aux["pred_energy_db"],
                    f0,
                    energy_db,
                )

                loss_g = (
                    22.0 * rec["mel"]
                    + 5.0 * rec["stft_mag"]
                    + 2.5 * rec["stft_sc"]
                    + 6.0 * rec["delta"]
                    + 4.0 * rec["rms"]
                    + 15.0 * rec["silence"]
                    + 2.0 * loss_sub_f0
                    + 1.5 * loss_env
                    + 1.5 * loss_hpv
                    + 1.5 * loss_pitch["pitch_total"]
                )

                loss_adv_val = 0.0
                loss_fm_val = 0.0
                if gan_active:
                    gan_ramp = min(1.0, (step - args.gan_start) / max(1.0, float(args.gan_ramp)))
                    if use_san:
                        with torch.no_grad():
                            _, f_rs = disc.forward_single(wav, san_training=False, return_fmaps=True)
                        y_gs, f_gs = disc.forward_single(y_hat, san_training=False, return_fmaps=True)
                        loss_adv, _ = bigvsan_generator_loss(y_gs)
                        loss_fm = relative_feature_loss(f_rs, f_gs)
                    else:
                        _, y_gs, f_rs, f_gs = disc(wav, y_hat)
                        loss_adv, _ = generator_loss(y_gs)
                        loss_fm = feature_loss(f_rs, f_gs)
                    loss_g = loss_g + gan_ramp * (1.0 * loss_adv + 2.0 * loss_fm)
                    loss_adv_val = float(loss_adv.item())
                    loss_fm_val = float(loss_fm.item())

            scaler_g.scale(loss_g).backward()
            scaler_g.unscale_(opt_g)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler_g.step(opt_g)
            scaler_g.update()

            sched_g.step()
            if gan_active:
                sched_d.step()
            update_ema(ema_model, model, decay=args.ema_decay)

            step += 1

            if step % args.log_every == 0 or step == 1:
                dt = (time.perf_counter() - t0) / max(1, (step - start_step))
                lr_now = opt_g.param_groups[0]["lr"]
                print(
                    f"step={step}/{args.steps} | mel={rec['mel'].item():.4f} | "
                    f"stft={rec['stft_mag'].item():.4f} | pitch={loss_pitch['pitch_f0'].item():.4f} | "
                    f"adv={loss_adv_val:.3f} | d={loss_d_val:.3f} | lr={lr_now:.2e} | {dt * 1000:.1f} ms/step",
                    flush=True,
                )
                if writer is not None:
                    writer.add_scalar("loss/mel", rec["mel"].item(), step)
                    writer.add_scalar("loss/stft_mag", rec["stft_mag"].item(), step)
                    writer.add_scalar("loss/rms", rec["rms"].item(), step)
                    writer.add_scalar("loss/pitch_f0", loss_pitch["pitch_f0"].item(), step)
                    writer.add_scalar("loss/pitch_vuv", loss_pitch["pitch_vuv"].item(), step)
                    writer.add_scalar("loss/adv", loss_adv_val, step)
                    writer.add_scalar("loss/fm", loss_fm_val, step)
                    writer.add_scalar("loss/disc", loss_d_val, step)
                    writer.add_scalar("lr/gen", lr_now, step)

            if step % args.save_every == 0 or step == args.steps:
                tag = f"step_{step}"
                ema_model.export_package(out_dir / f"hsvocoder_{tag}.pth", fp16=False, metadata={"step": step})
                ema_model.export_package(out_dir / f"hsvocoder_{tag}_fp16.pth", fp16=True, metadata={"step": step})
                torch.save(
                    {
                        "step": step,
                        "config": cfg.to_dict(),
                        "model": model.state_dict(),
                        "ema": ema_model.state_dict(),
                        "disc": disc.state_dict(),
                        "opt_g": opt_g.state_dict(),
                        "opt_d": opt_d.state_dict(),
                        "sched_g": sched_g.state_dict(),
                        "sched_d": sched_d.state_dict(),
                    },
                    str(out_dir / "latest_train_state.pt"),
                )
                print(f"[hsvocoder] Saved checkpoint packages at step {step} -> {out_dir}", flush=True)

    if writer is not None:
        writer.close()


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train standalone HSVocoder")
    p.add_argument("--data", type=str, required=True, help="Directory of WAV/FLAC files or JSON manifest")
    p.add_argument("--output-dir", type=str, required=True, help="Directory to save checkpoints and logs")
    p.add_argument("--config", type=str, default="48k_base", help="Preset name (48k_base, 48k_small, 24k_base) or JSON path")
    p.add_argument("--steps", type=int, default=250000, help="Total training steps")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--segment-frames", type=int, default=128, help="Segment length in 10 ms frames (128 = 1.28 s)")
    p.add_argument("--lr-g", type=float, default=2e-4)
    p.add_argument("--lr-d", type=float, default=2e-4)
    p.add_argument("--lr-min", type=float, default=1e-5)
    p.add_argument("--gan-start", type=int, default=15000, help="Step to enable discriminator & adversarial loss")
    p.add_argument("--gan-ramp", type=int, default=10000, help="Linear ramp steps for adversarial weights")
    p.add_argument("--pitch-warmup", type=int, default=5000, help="Steps before mixing predicted F0 into generator")
    p.add_argument("--pred-f0-prob", type=float, default=0.35, help="Probability of Mel-only forward pass per step")
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--disc", type=str, choices=["san", "dual"], default="san", help="Discriminator suite (san = 12-head MultiDomainSAN, dual = legacy 8-head)")
    p.add_argument("--precision", type=str, choices=["bf16", "fp16", "fp32"], default="bf16")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--save-every", type=int, default=25000)
    p.add_argument("--resume", type=str, default=None, help="Path to latest_train_state.pt")
    p.add_argument("--reset-scheduler", action="store_true", help="Start a fresh cosine LR schedule on resume")
    p.add_argument("--device", type=str, default=None)
    return p


def main() -> None:
    train(build_argparser().parse_args())


if __name__ == "__main__":
    main()
