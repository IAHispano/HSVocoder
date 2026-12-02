"""Zero-checkpoint efficiency, multi-rate adaptation, and streaming latency benchmark."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from benchmarks.metrics import compute_streaming_seam_ratio
from hsvc_vocoder import HSVCVocoder, HSVCVocoderStreamer, load_config


def bench_model_speed(
    preset: str,
    device: str = "cpu",
    duration_s: float = 5.0,
    iters: int = 5,
    mode: str = "mel_only",
    target_sr: int | None = None,
) -> Dict:
    cfg = load_config(preset)
    model = HSVCVocoder(cfg).to(device).eval()
    if target_sr is not None and target_sr != cfg.sample_rate:
        model.adapt_sample_rate(target_sr)
    T = int(round(duration_s * 100.0))
    mel = torch.randn(1, cfg.n_mels, T, device=device)
    f0 = torch.full((1, T), 220.0, device=device) if mode == "mel_f0" else None
    vuv = torch.ones((1, T), device=device) if mode == "mel_f0" else None
    e_db = torch.full((1, T), -18.0, device=device) if mode == "mel_f0" else None

    with torch.inference_mode():
        _ = model(mel, f0=f0, vuv=vuv, energy_db=e_db)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            out = model(mel, f0=f0, vuv=vuv, energy_db=e_db)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)

    med_s = float(np.median(times))
    actual_dur = out.shape[-1] / float(model.config.sample_rate)
    return {
        "preset": preset,
        "mode": mode,
        "sample_rate": model.config.sample_rate,
        "params_m": round(model.count_parameters(False) / 1e6, 2),
        "fp16_mb": round(model.count_parameters(False) * 2 / (1024 * 1024), 2),
        "duration_s": round(actual_dur, 3),
        "latency_ms": round(med_s * 1000.0, 2),
        "rtf": round(med_s / actual_dur, 4),
        "x_realtime": round(actual_dur / med_s, 1),
    }


def bench_streaming(preset: str, device: str = "cpu", duration_s: float = 2.0, chunk_frames: int = 8) -> Dict:
    cfg = load_config(preset)
    model = HSVCVocoder(cfg).to(device).eval()
    streamer = HSVCVocoderStreamer(model, context_frames=60, lookahead_frames=2, crossfade_samples=cfg.hop_dec, device=device)
    T = int(round(duration_s * 100.0))
    torch.manual_seed(0)
    mel = torch.randn(1, cfg.n_mels, T, device=device)
    f0 = torch.full((1, T), 220.0, device=device)
    vuv = torch.ones((1, T), device=device)
    e_db = torch.full((1, T), -18.0, device=device)

    with torch.inference_mode():
        full_wav = model(mel, f0=f0, vuv=vuv, energy_db=e_db)[0, 0].cpu().numpy()
        # Warmup
        _ = streamer.stream_mel(mel, f0=f0, vuv=vuv, energy_db=e_db, chunk_frames=chunk_frames)
        t0 = time.perf_counter()
        stream_wav = streamer.stream_mel(mel, f0=f0, vuv=vuv, energy_db=e_db, chunk_frames=chunk_frames)
        dt = time.perf_counter() - t0

    n_chunks = int(np.ceil(T / chunk_frames))
    seam_ratio = compute_streaming_seam_ratio(full_wav, stream_wav, cfg.sample_rate, chunk_frames=chunk_frames)
    return {
        "preset": preset,
        "chunk_ms": chunk_frames * 10,
        "lookahead_ms": 25,
        "per_chunk_ms": round((dt / n_chunks) * 1000.0, 2),
        "stream_rtf": round(dt / duration_s, 4),
        "seam_click_ratio": round(seam_ratio, 3),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark HSVC-Vocoder speed, multi-rate, and streaming")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--threads", type=int, default=None, help="Override torch.set_num_threads on CPU")
    p.add_argument("--duration", type=float, default=5.0)
    p.add_argument("--iters", type=int, default=5)
    p.add_argument("--out-json", type=str, default=None)
    args = p.parse_args()

    if args.threads is not None:
        torch.set_num_threads(args.threads)

    rows: List[Dict] = []
    for preset in ("48k_base", "48k_small", "24k_base"):
        for mode in ("mel_only", "mel_f0"):
            rows.append(bench_model_speed(preset, args.device, args.duration, args.iters, mode))

    # Multi-rate zero-shot adaptation from single 48k_base checkpoint
    multirate_rows = [
        bench_model_speed("48k_base", args.device, args.duration, args.iters, "mel_only", target_sr=sr)
        for sr in (16000, 24000, 32000, 44100, 48000)
    ]

    stream_rows = [bench_streaming(preset, args.device, duration_s=2.0, chunk_frames=8) for preset in ("48k_base", "48k_small", "24k_base")]

    print(f"=== HSVC-Vocoder Efficiency Benchmark (device={args.device}, threads={torch.get_num_threads()}) ===\n")
    print("| Preset | Mode | SR (Hz) | Params (M) | FP16 (MB) | Latency (ms / 5s) | RTF ↓ | Speed (xRT) ↑ |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in rows:
        print(
            f"| `{r['preset']}` | {r['mode']} | {r['sample_rate']} | {r['params_m']:.2f} | "
            f"{r['fp16_mb']:.1f} | {r['latency_ms']:.1f} | {r['rtf']:.4f} | {r['x_realtime']:.1f}x |"
        )

    print("\n=== Single-Checkpoint Multi-Rate Native Adaptation (`48k_base`, Mel-only) ===\n")
    print("| Target SR (Hz) | Latency (ms / 5s) | RTF ↓ | Speed (xRT) ↑ |")
    print("| ---: | ---: | ---: | ---: |")
    for r in multirate_rows:
        print(f"| {r['sample_rate']} | {r['latency_ms']:.1f} | {r['rtf']:.4f} | {r['x_realtime']:.1f}x |")

    print("\n=== Phase-Continuous Streaming Benchmark (80 ms chunks, 25 ms lookahead) ===\n")
    print("| Preset | Chunk (ms) | Lookahead (ms) | Per-Chunk Compute (ms) | Stream RTF ↓ | Seam Click Ratio |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for r in stream_rows:
        print(
            f"| `{r['preset']}` | {r['chunk_ms']} | {r['lookahead_ms']} | "
            f"{r['per_chunk_ms']:.2f} | {r['stream_rtf']:.4f} | {r['seam_click_ratio']:.3f} |"
        )

    if args.out_json:
        Path(args.out_json).write_text(
            json.dumps({"presets": rows, "multirate": multirate_rows, "streaming": stream_rows}, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
