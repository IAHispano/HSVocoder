# HSVocoder

**Standalone multi-rate harmonic-spectral neural vocoder** extracted from the synthesis core of [HSVC](https://github.com/IAHispano/HSVC), engineered to compete directly with **HiFi-GAN**, **Vocos**, **BigVGAN v2**, and **Wavehax** across 16–48 kHz speech and singing synthesis.

## Highlights

- **Dual-Mode Drop-In API**:
  - **Mel-only (`vocoder(mel)`)**: Drop-in replacement for HiFi-GAN, Vocos, and BigVGAN using a built-in lightweight `MelPitchHead` (<0.4M params) that predicts continuous F0, voicing, and frame loudness directly from 100 Hz log-Mel spectrograms.
  - **Mel + F0 (`vocoder(mel, f0=f0, vuv=vuv)`)**: Explicit pitch/voicing control for singing synthesis, voice conversion, and expressive TTS (direct competitor to Wavehax / SiFiGAN / NSF-HiFiGAN).
- **Exact $O(C)$ Bandlimited Harmonic Source**: Closed-form raised-cosine-tapered Dirichlet kernel generates exact bandlimited aligned ($C=1$) and phase-scattered ($C=7$) glottal pulse trains in constant time regardless of pitch or sample rate, paired with 3-channel glottal-synchronized aperiodic noise.
- **Single-Checkpoint Multi-Rate Synthesis (16–48 kHz)**: Constant-Hz-spacing STFT and prefix-sliced minimum-phase ERB bases allow one 48 kHz checkpoint to adapt natively to `16k`, `24k`, `32k`, `40k`, `44.1k`, or `48k` via `model.adapt_sample_rate(target_sr)` with zero retraining and zero weight mutation.
- **Artifact-Free V5 Spectral Synthesis**:
  - Liftered minimum-phase cepstral ERB harmonic filters + polar half-hop interleaved iSTFT eliminate 200 Hz frame-rate comb lines.
  - Per-frame `CausalFreqGroupNorm` in 2D spectral blocks removes cross-time future leakage so offline and streaming statistics match identically.
  - Knee-transparent `soft_headroom_limit` (`[-0.85, +0.85]` exact identity, C1-smooth ceiling at `0.995`) preserves vocal transient crest factor without clipping.
  - Triple energy gating guarantees a clean digital silence floor (`< -70 dBFS`).
- **12-Head Multi-Domain SAN Training Suite (`v0.2.0`)**:
  - `MultiDomainSANDiscriminator` (5 MPD + 3 Compressed STFT Magnitude + 3 HF Phase-Relation + 1 Hilbert Analytic-Envelope SAN heads) paired with `SubbandEnvelopeLoss`, `HarmonicPeakValleyLoss`, and `relative_feature_loss` for HSVC V5 parity.
- **Low-Latency Phase-Continuous Streaming**: Bounded lookahead (`25 ms`: 20 ms 100 Hz encoder + 5 ms 200 Hz decoder) with `float64` harmonic phase accumulation, shared overlapping noise timelines, and raised-cosine crossfading via `HSVocoderStreamer`.

---

## Model Presets

| Preset | Sample Rate | Mel Bins | Params | FP16 Size | Target Use Case |
| --- | ---: | ---: | ---: | ---: | --- |
| `48k_base` | 48 kHz (adapts 16–48 kHz) | 128 | 16.10M | 30.7 MB | High-fidelity 48 kHz speech & singing |
| `48k_small` | 48 kHz (adapts 16–48 kHz) | 128 | 5.57M | 10.6 MB | Ultra-fast CPU & real-time streaming |
| `24k_base` | 24 kHz (adapts 16–24 kHz) | 100 | 14.91M | 28.4 MB | Matched 24 kHz Vocos / BigVGAN / Wavehax comparison |

---

## Installation

```bash
git clone https://github.com/IAHispano/HSVocoder.git
cd HSVocoder
pip install -e .

# Optional extras:
pip install -e ".[train]"  # TensorBoard + training utilities
pip install -e ".[bench]"  # pesq, pystoi, vocos baseline comparisons
```

---

## Quick Start

### 1. Mel-Only Drop-In Synthesis (Vocos / HiFi-GAN / BigVGAN style)

```python
import torch
from hsvocoder import HSVocoder, load_config

model = HSVocoder(load_config("48k_base")).eval()
# Or load trained weights:
# model = HSVocoder.from_package("hsvocoder_48k_base.pth", device="cuda")

mel_fn = model.build_mel_frontend()
wav = torch.randn(1, 1, 48000)          # 1 s of 48 kHz audio
mel, energy_db = mel_fn(wav)            # [1, 128, 100], [1, 100]

with torch.inference_mode():
    recon = model(mel)                  # [1, 1, 48000]
```

### 2. Explicit Pitch-Conditioned Synthesis (Wavehax / NSF-HiFiGAN style)

```python
f0 = torch.full((1, 100), 220.0)        # 100 Hz F0 contour in Hz (0 = unvoiced)
vuv = torch.ones((1, 100))              # Optional voicing confidence in [0, 1]

with torch.inference_mode():
    recon = model(mel, f0=f0, vuv=vuv, energy_db=energy_db)
```

### 3. Single-Checkpoint Multi-Rate Output (Zero Retraining)

```python
model.adapt_sample_rate(24000)          # Switch natively to 24 kHz
with torch.inference_mode():
    recon_24k = model(mel)              # [1, 1, 24000]
```

### 4. Real-Time Phase-Continuous Streaming

```python
from hsvocoder import HSVocoderStreamer

streamer = HSVocoderStreamer(model, context_frames=60, lookahead_frames=2, crossfade_samples=240)
wav_np = streamer.stream_mel(mel, chunk_frames=8)  # 80 ms chunks, 25 ms lookahead
```

---

## Training

Train from scratch on any folder of `.wav`/`.flac` files (or a JSON manifest) with automatic `bfloat16` or `float16` (`GradScaler`) mixed precision:

```bash
python -m hsvocoder.train \
    --data /path/to/audio_corpus \
    --output-dir runs/hsvocoder_48k_base \
    --config 48k_base \
    --steps 250000 \
    --batch-size 16 \
    --precision bf16
```

To extend a completed run (e.g., 250k → 500k steps) with a fresh Stage-2 cosine decay:

```bash
python -m hsvocoder.train \
    --data /path/to/audio_corpus \
    --output-dir runs/hsvocoder_48k_base \
    --config 48k_base \
    --steps 500000 \
    --lr-g 1e-4 --lr-d 1e-4 --lr-min 1e-5 \
    --resume runs/hsvocoder_48k_base/latest_train_state.pt \
    --reset-scheduler
```

### Commercially Clean Open Training Recipe (CC-BY-4.0 / Apache-2.0 Compatible)

To publish open-weights vocoder checkpoints without non-commercial dataset restrictions, combine:
- **Speech (44.1–48 kHz)**: VCTK (`CC-BY-4.0`), HiFi-TTS (`CC-BY-4.0`), LibriTTS-R (`CC-BY-4.0` at 24 kHz)
- **Singing (44.1–48 kHz)**: VocalSet (`CC-BY-4.0`), OpenSinger / CSD (`CC-BY-NC` excluded for commercial release)

Optional precomputed 100 Hz F0 sidecars (`<audio_file>.f0.npy`) are automatically picked up by `AudioSegmentDataset` if present; otherwise a fast built-in autocorrelation F0 estimator provides pitch-head supervision on the fly.

---

## Standardized Vocoder Benchmark Suite

`benchmarks/run_benchmark.py` evaluates HSVocoder alongside **Vocos**, **BigVGAN v2**, **HiFi-GAN**, and **Wavehax** using the exact metrics reported across modern neural vocoder literature:

- **Spectral Fidelity**: Multi-Resolution STFT Log-Magnitude L1 & Spectral Convergence, Log-Mel L1, Time-Local Log-Spectral Distance (`LSD dB`).
- **Pitch & Periodicity**: Periodicity RMSE, V/UV F1, Pitch F1 @ 50 cents, Median F0 Cents Error.
- **Perceptual (optional `pip install -e ".[bench]"`)**: Wideband PESQ (`16 kHz`), STOI.
- **Artifact & Streaming Probes**: Sub-$f_0$ buzz ratio (`dB`), 200 Hz comb prominence (`dB`), HF clicks (`>4 kHz`), Silence floor (`dBFS`), and streaming chunk seam click ratio.

```bash
# 1. Efficiency, multi-rate, and streaming speed benchmark (runs without checkpoints):
python -m benchmarks.speed_benchmark --device cpu --threads 4

# 2. Standardized copy-synthesis quality benchmark against external vocoders:
python -m benchmarks.run_benchmark \
    --audio-dir /path/to/test_wavs \
    --models \
        hsvc:runs/hsvocoder_48k_base/hsvocoder_step_250000.pth:mel_only \
        hsvc:runs/hsvocoder_48k_base/hsvocoder_step_250000.pth:mel_f0 \
        vocos:charactr/vocos-mel-24khz \
        bigvgan:nvidia/bigvgan_v2_44khz_128band_512x \
        hifigan:speechbrain/tts-hifigan-libritts-16kHz \
    --device cuda \
    --out-json benchmark_results.json \
    --out-md benchmark_table.md
```

---

## CPU Efficiency Results

Measured on CPU (`--device cpu --threads 4`, 5-second clips, PyTorch 2.11):

### Full-Utterance Synthesis (5 s audio)

| Preset | Mode | SR (Hz) | Params (M) | FP16 (MB) | Latency (ms / 5s) | RTF ↓ | Speed (xRT) ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `48k_base` | `mel_only` | 48000 | 16.10 | 30.7 | 675.5 | 0.1351 | 7.4x |
| `48k_base` | `mel_f0` | 48000 | 16.10 | 30.7 | 714.1 | 0.1428 | 7.0x |
| `48k_small` | `mel_only` | 48000 | 5.57 | 10.6 | 314.3 | 0.0629 | 15.9x |
| `48k_small` | `mel_f0` | 48000 | 5.57 | 10.6 | 358.0 | 0.0716 | 14.0x |
| `24k_base` | `mel_only` | 24000 | 14.91 | 28.4 | 424.2 | 0.0848 | 11.8x |
| `24k_base` | `mel_f0` | 24000 | 14.91 | 28.4 | 379.0 | 0.0758 | 13.2x |

### Single-Checkpoint Multi-Rate Native Adaptation (`48k_base`, Mel-only)

| Target SR (Hz) | Latency (ms / 5s) | RTF ↓ | Speed (xRT) ↑ |
| ---: | ---: | ---: | ---: |
| 16000 | 562.0 | 0.1124 | 8.9x |
| 24000 | 617.0 | 0.1234 | 8.1x |
| 32000 | 648.5 | 0.1297 | 7.7x |
| 44100 | 654.9 | 0.1310 | 7.6x |
| 48000 | 629.0 | 0.1258 | 7.9x |

### Phase-Continuous Streaming (80 ms chunks, 25 ms lookahead)

| Preset | Chunk (ms) | Lookahead (ms) | Per-Chunk Compute (ms) | Stream RTF ↓ | Seam Click Ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| `48k_base` | 80 | 25 | 52.07 | 0.6509 | 1.058 |
| `48k_small` | 80 | 25 | 32.34 | 0.4042 | 1.056 |
| `24k_base` | 80 | 25 | 40.07 | 0.5009 | 1.052 |

---

## Running Unit Tests

```bash
python tests/test_vocoder.py
```

## License

MIT License — see [LICENSE](LICENSE).
