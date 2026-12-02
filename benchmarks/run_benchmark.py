"""End-to-end standardized copy-synthesis vocoder benchmark runner.

Compares HSVC-Vocoder against external vocoders (Vocos, BigVGAN v2, HiFi-GAN, Wavehax)
on the exact same test audio directory and exports JSON + Markdown comparison tables.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import soundfile as sf

from benchmarks.baselines import build_runner
from benchmarks.metrics import evaluate_pair
from hsvc_vocoder.train import AUDIO_EXTS, _resample_audio


def format_markdown_table(results: List[Dict]) -> str:
    cols = [
        ("Model", "name", None),
        ("SR", "sample_rate", "{:d}"),
        ("Params (M)", "params_m", "{:.2f}"),
        ("RTF ↓", "rtf", "{:.4f}"),
        ("Mel L1 ↓", "mel_l1", "{:.4f}"),
        ("MR-STFT ↓", "mr_stft_mag", "{:.4f}"),
        ("LSD (dB) ↓", "lsd_db", "{:.3f}"),
        ("Per. RMSE ↓", "periodicity_rmse", "{:.4f}"),
        ("V/UV F1 ↑", "vuv_f1", "{:.4f}"),
        ("F0 Cents ↓", "median_cents_err", "{:.1f}"),
        ("Sub-F0 (dB) ↓", "sub_f0_buzz_db", "{:.2f}"),
        ("200Hz Comb ↓", "comb_200hz_db", "{:.2f}"),
        ("HF Clicks ↓", "hf_clicks", "{:.2f}"),
    ]
    if any("pesq_wb" in r for r in results):
        cols.append(("PESQ ↑", "pesq_wb", "{:.3f}"))
    if any("stoi" in r for r in results):
        cols.append(("STOI ↑", "stoi", "{:.4f}"))

    header = "| " + " | ".join(c[0] for c in cols) + " |"
    sep = "| " + " | ".join("---" if i == 0 else "---:" for i in range(len(cols))) + " |"
    rows = [header, sep]
    for r in results:
        vals = []
        for _, key, fmt in cols:
            v = r.get(key)
            if v is None or (isinstance(v, float) and np.isnan(v)):
                vals.append("—")
            elif fmt is None:
                vals.append(str(v))
            else:
                vals.append(fmt.format(v))
        rows.append("| " + " | ".join(vals) + " |")
    return "\n".join(rows)


def main() -> None:
    p = argparse.ArgumentParser(description="Run standardized vocoder copy-synthesis benchmark")
    p.add_argument("--audio-dir", type=str, required=True, help="Directory of test WAV/FLAC files")
    p.add_argument(
        "--models",
        type=str,
        nargs="+",
        required=True,
        help="Runner specs, e.g. hsvc:/path/ckpt.pth:mel_only hsvc:/path/ckpt.pth:mel_f0 vocos:charactr/vocos-mel-24khz",
    )
    p.add_argument("--max-files", type=int, default=50)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--out-json", type=str, default=None)
    p.add_argument("--out-md", type=str, default=None)
    args = p.parse_args()

    audio_files = sorted(f for f in Path(args.audio_dir).rglob("*") if f.suffix.lower() in AUDIO_EXTS)
    if args.max_files > 0:
        audio_files = audio_files[: args.max_files]
    if not audio_files:
        raise RuntimeError(f"No audio files found in {args.audio_dir}")

    clips = []
    for f in audio_files:
        wav, sr = sf.read(str(f), dtype="float32", always_2d=True)
        clips.append((f.name, wav.mean(axis=1), sr))

    summary_rows: List[Dict] = []
    for spec in args.models:
        try:
            runner = build_runner(spec, device=args.device)
        except ImportError as exc:
            print(f"[SKIP] {spec}: {exc}")
            continue

        print(f"[BENCH] {runner.name} | {len(clips)} clips | device={args.device}")
        per_clip: List[Dict[str, float]] = []
        total_audio_sec = 0.0
        total_infer_sec = 0.0

        # Warmup on first clip
        _ = runner.copy_synthesize(clips[0][1], clips[0][2])

        for _, wav, orig_sr in clips:
            ref_sr = _resample_audio(wav, orig_sr, runner.sample_rate)
            t0 = time.perf_counter()
            gen = runner.copy_synthesize(wav, orig_sr)
            dt = time.perf_counter() - t0
            total_infer_sec += dt
            total_audio_sec += len(ref_sr) / float(runner.sample_rate)
            per_clip.append(evaluate_pair(ref_sr, gen, runner.sample_rate))

        row: Dict = {
            "spec": spec,
            "name": runner.name,
            "sample_rate": runner.sample_rate,
            "params_m": runner.param_count / 1e6,
            "rtf": total_infer_sec / max(total_audio_sec, 1e-6),
            "n_clips": len(clips),
        }
        keys = sorted({k for d in per_clip for k in d.keys()})
        for k in keys:
            vals = [d[k] for d in per_clip if k in d and not np.isnan(d[k])]
            if vals:
                row[k] = float(np.mean(vals))
        summary_rows.append(row)

    md = format_markdown_table(summary_rows)
    print("\n" + md + "\n")

    if args.out_json:
        Path(args.out_json).write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")
    if args.out_md:
        Path(args.out_md).write_text(md + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
