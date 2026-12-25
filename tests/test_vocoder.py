"""Comprehensive CPU unit tests for standalone HSVocoder."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from benchmarks.metrics import evaluate_pair
from hsvocoder import (
    DualDomainDiscriminator,
    HSVocoder,
    HSVocoderStreamer,
    MelFrontend,
    VocoderConfig,
    VocoderLoss,
    bandlimited_pulse,
    compute_sub_f0_noise_loss,
    discriminator_loss,
    feature_loss,
    generator_loss,
    load_config,
    pitch_head_loss,
)


def _direct_pulse_fp64(
    turns: torch.Tensor,
    f0: torch.Tensor,
    phases: torch.Tensor,
    top_hz: float,
    taper_hz: float = 800.0,
) -> torch.Tensor:
    """Reference O(N_harm) float64 direct cosine sum for validating closed-form bandlimited_pulse."""
    classes = phases.shape[0]
    start_hz = top_hz - taper_hz
    f0_d = f0.double().clamp_min(35.0)
    turns_d = turns.double()
    phases_d = phases.double()
    max_k = int(math.ceil(top_hz / float(f0_d.min().item())))
    total = torch.zeros_like(turns_d)
    for k in range(1, max_k + 1):
        freq = k * f0_d
        active = freq < top_hz
        if not active.any():
            break
        w = torch.where(
            freq <= start_hz,
            torch.ones_like(freq),
            0.5 * (1.0 + torch.cos(math.pi * (freq - start_hz) / taper_hz)),
        )
        w = torch.where(active, w, torch.zeros_like(w))
        ph = phases_d[k % classes]
        total = total + w * torch.cos(2.0 * math.pi * k * turns_d + ph)
    n_harm = (top_hz / f0_d - 0.5).clamp_min(1.0)
    return (total * torch.rsqrt(0.5 * n_harm) * 0.25).float()


class TestHSVocoder(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)

    def test_closed_form_bandlimited_pulse_accuracy(self) -> None:
        """Closed-form O(C) Dirichlet pulse matches float64 direct sum to < 2e-5 RMS (>100 dB SNR)."""
        top_hz = 0.99 * 24000.0
        scatter = torch.tensor([0.0, 2.39996, 4.79993, 0.91671, 3.31667, 5.71664, 1.83342])
        for f0_hz in (65.0, 220.0, 880.0):
            f0 = torch.full((1, 1024), f0_hz)
            turns = torch.remainder(torch.cumsum(f0.double() / 48000.0, dim=-1), 1.0)
            for phases in (torch.zeros(1), scatter):
                fast = bandlimited_pulse(turns, f0, phases, top_hz=top_hz)
                ref = _direct_pulse_fp64(turns, f0, phases, top_hz=top_hz)
                diff = (fast - ref).abs()
                rms_err = float(torch.sqrt(diff.pow(2).mean()).item())
                max_err = float(diff.max().item())
                self.assertLess(rms_err, 2e-5, f"f0={f0_hz}, C={len(phases)}, rms={rms_err}")
                self.assertLess(max_err, 1e-3, f"f0={f0_hz}, C={len(phases)}, max={max_err}")

    def test_presets_both_modes(self) -> None:
        """All 3 presets work in Mel-only and Mel+F0 modes with exact output lengths."""
        for preset in ("48k_base", "48k_small", "24k_base"):
            cfg = load_config(preset)
            model = HSVocoder(cfg).eval()
            mel_fn = model.build_mel_frontend()
            T = 40
            wav_in = 0.1 * torch.randn(2, 1, T * cfg.hop_in)
            mel, energy_db = mel_fn(wav_in)
            self.assertEqual(tuple(mel.shape), (2, cfg.n_mels, T))
            self.assertEqual(tuple(energy_db.shape), (2, T))

            with torch.no_grad():
                out_mel_only = model(mel)
                f0 = torch.full((2, T), 220.0)
                vuv = torch.ones((2, T))
                out_mel_f0, aux = model(mel, f0=f0, vuv=vuv, energy_db=energy_db, return_aux=True)

            self.assertEqual(tuple(out_mel_only.shape), (2, 1, T * cfg.hop_in))
            self.assertEqual(tuple(out_mel_f0.shape), (2, 1, T * cfg.hop_in))
            self.assertTrue(torch.isfinite(out_mel_only).all())
            self.assertTrue(torch.isfinite(out_mel_f0).all())
            self.assertIn("end_turns", aux)
            self.assertIn("pred_f0", aux)

    def test_multirate_zero_shot_adaptation(self) -> None:
        """Single 48k model adapts cleanly across 16k, 24k, 32k, 40k, 44.1k, and 48k."""
        model = HSVocoder(load_config("48k_small")).eval()
        T = 25
        mel = torch.randn(1, model.config.n_mels, T)
        w_before = model.head_1d.weight.detach().clone()

        for sr in (16000, 24000, 32000, 40000, 44100, 48000):
            model.adapt_sample_rate(sr)
            with torch.no_grad():
                out = model(mel)
            expected_samples = T * int(round(sr / 100.0))
            self.assertEqual(tuple(out.shape), (1, 1, expected_samples), f"sr={sr}")
            self.assertTrue(torch.isfinite(out).all(), f"non-finite output at sr={sr}")

        self.assertTrue(torch.equal(w_before, model.head_1d.weight))

    def test_streaming_phase_continuity(self) -> None:
        """Streamer works in Mel-only and Mel+F0 modes with exact length and finite output."""
        cfg = load_config("48k_small")
        model = HSVocoder(cfg).eval()
        streamer = HSVocoderStreamer(model, context_frames=20, lookahead_frames=2, crossfade_samples=cfg.hop_dec)
        T = 64
        mel = torch.randn(1, cfg.n_mels, T)
        f0 = torch.full((1, T), 196.0)
        vuv = torch.ones((1, T))
        e_db = torch.full((1, T), -20.0)

        out_f0 = streamer.stream_mel(mel, f0=f0, vuv=vuv, energy_db=e_db, chunk_frames=8)
        out_mel = streamer.stream_mel(mel, chunk_frames=8)

        self.assertEqual(len(out_f0), T * cfg.hop_in)
        self.assertEqual(len(out_mel), T * cfg.hop_in)
        self.assertTrue(np.isfinite(out_f0).all())
        self.assertTrue(np.isfinite(out_mel).all())

    def test_package_export_roundtrip(self) -> None:
        """FP32 and FP16 package export/load roundtrip preserves exact/close output & target_sr."""
        model = HSVocoder(load_config("48k_small")).eval()
        mel = torch.randn(1, model.config.n_mels, 20)
        f0 = torch.full((1, 20), 220.0)
        vuv = torch.ones((1, 20))
        e_db = torch.full((1, 20), -18.0)
        noise = torch.randn(1, 20 * model.config.hop_in)

        with torch.no_grad():
            ref = model(mel, f0=f0, vuv=vuv, energy_db=e_db, source_noise=noise)

        with tempfile.TemporaryDirectory() as tmp:
            p32 = Path(tmp) / "m32.pth"
            p16 = Path(tmp) / "m16.pth"
            model.export_package(p32, fp16=False, metadata={"step": 100})
            model.export_package(p16, fp16=True, metadata={"step": 100})

            m32 = HSVocoder.from_package(p32, device="cpu")
            m16 = HSVocoder.from_package(p16, device="cpu")
            m24 = HSVocoder.from_package(p32, device="cpu", target_sr=24000)

            with torch.no_grad():
                o32 = m32(mel, f0=f0, vuv=vuv, energy_db=e_db, source_noise=noise)
                o16 = m16(mel, f0=f0, vuv=vuv, energy_db=e_db, source_noise=noise)
                o24 = m24(mel)

            self.assertLess(float((ref - o32).abs().max().item()), 1e-6)
            self.assertLess(float((ref - o16).abs().max().item()), 1e-2)
            self.assertEqual(o24.shape[-1], 20 * 240)

    def test_training_step_and_gradients(self) -> None:
        """Smoke test full generator + discriminator + pitch-head training backward pass."""
        cfg = VocoderConfig(
            sample_rate=24000,
            ref_sample_rate=24000,
            n_mels=64,
            mel_n_fft=1024,
            mel_win_length=960,
            hop_in=240,
            hop_dec=120,
            win_dec=480,
            n_fft_dec=1024,
            n_erb_bands=64,
            erb_2d_bins=32,
            hidden_dim=64,
            n_enc_layers=2,
            n_dec_1d_layers=1,
            n_spec_2d_layers=1,
            spec_2d_channels=16,
            pitch_head_dim=32,
            pitch_head_layers=2,
        )
        model = HSVocoder(cfg).train()
        disc = DualDomainDiscriminator(sample_rate=cfg.sample_rate).train()
        rec_fn = VocoderLoss(sr=cfg.sample_rate, hop_in=cfg.hop_in)
        mel_fn = model.build_mel_frontend()

        T = 32
        t = torch.arange(T * cfg.hop_in, dtype=torch.float32) / cfg.sample_rate
        wav = (0.25 * torch.sin(2.0 * math.pi * 240.0 * t)).view(1, 1, -1).repeat(2, 1, 1)
        f0 = torch.full((2, T), 240.0)
        vuv = torch.ones((2, T))
        mel, energy_db = mel_fn(wav)

        y_hat, aux = model(mel, f0=f0, vuv=vuv, energy_db=energy_db, reduce_artifacts=False, return_aux=True)

        # Discriminator step
        y_rs, y_gs, _, _ = disc(wav, y_hat.detach())
        loss_d, _, _ = discriminator_loss(y_rs, y_gs)
        loss_d.backward()
        self.assertTrue(torch.isfinite(loss_d))

        # Generator step
        rec = rec_fn(wav, y_hat, energy_db=energy_db)
        l_sub = compute_sub_f0_noise_loss(y_hat, wav, f0, energy_db, cfg.sample_rate, cfg.hop_in)
        l_pitch = pitch_head_loss(aux["pred_log_f0"], aux["pred_vuv_logits"], aux["pred_energy_db"], f0, energy_db)
        _, y_gs2, f_rs, f_gs = disc(wav, y_hat)
        l_adv, _ = generator_loss(y_gs2)
        l_fm = feature_loss(f_rs, f_gs)
        loss_g = rec["mel"] + rec["stft_mag"] + rec["rms"] + l_sub + l_pitch["pitch_total"] + l_adv + l_fm
        loss_g.backward()

        self.assertTrue(torch.isfinite(loss_g))
        # Verify gradients flow to both main synthesis path AND pitch head
        self.assertIsNotNone(model.head_1d.weight.grad)
        self.assertGreater(float(model.head_1d.weight.grad.abs().sum().item()), 0.0)
        self.assertIsNotNone(model.pitch_head.out_proj.weight.grad)
        self.assertGreater(float(model.pitch_head.out_proj.weight.grad.abs().sum().item()), 0.0)

    def test_benchmark_metrics_sanity(self) -> None:
        """Self-comparison of a harmonic test wave yields ~0 spectral/pitch error."""
        sr = 24000
        t = np.arange(sr, dtype=np.float32) / sr
        wav = 0.3 * np.sin(2.0 * np.pi * 220.0 * t) + 0.15 * np.sin(2.0 * np.pi * 440.0 * t)
        m = evaluate_pair(wav, wav, sr)
        self.assertLess(m["mel_l1"], 1e-4)
        self.assertLess(m["lsd_db"], 1e-3)
        self.assertGreater(m["vuv_f1"], 0.99)
        self.assertLess(m["median_cents_err"], 0.5)

    def test_v5_parity_causal_norm_soft_limiter_and_san_discriminator(self) -> None:
        """Verify CausalFreqGroupNorm zero future leakage, soft limiter identity, and 12-head SAN training."""
        from hsvocoder import (
            CausalFreqGroupNorm,
            HarmonicPeakValleyLoss,
            MultiDomainSANDiscriminator,
            SubbandEnvelopeLoss,
            bigvsan_discriminator_loss,
            bigvsan_generator_loss,
            relative_feature_loss,
            soft_headroom_limit,
        )

        # 1. Soft limiter is exact identity inside [-0.85, 0.85] and bounded below 0.995
        x = torch.linspace(-2.0, 2.0, 401)
        y = soft_headroom_limit(x, knee=0.85, ceiling=0.995)
        inner = x.abs() <= 0.85
        self.assertTrue(torch.allclose(y[inner], x[inner], atol=1e-7))
        self.assertLessEqual(float(y.abs().max().item()), 0.995 + 1e-6)

        # 2. CausalFreqGroupNorm has zero future leakage
        gn = CausalFreqGroupNorm(4, 16).eval()
        a = torch.randn(1, 16, 32, 20)
        b = a.clone()
        b[:, :, :, 10:] = torch.randn_like(b[:, :, :, 10:]) * 50.0
        with torch.no_grad():
            self.assertTrue(torch.allclose(gn(a)[:, :, :, :10], gn(b)[:, :, :, :10], atol=1e-6))

        # 3. 12-head MultiDomainSANDiscriminator + SubbandEnvelopeLoss + HarmonicPeakValleyLoss
        sr = 24000
        hop = 240
        T = 24
        t = torch.arange(T * hop, dtype=torch.float32) / sr
        wav = (0.25 * torch.sin(2.0 * math.pi * 220.0 * t)).view(1, 1, -1).repeat(2, 1, 1)
        fake = (wav + 0.02 * torch.randn_like(wav)).requires_grad_(True)
        f0 = torch.full((2, T), 220.0)

        disc = MultiDomainSANDiscriminator(sample_rate=sr).train()
        self.assertEqual(len(disc.discs), 12)
        y_rs, y_gs, _, _ = disc(wav, fake.detach(), san_training=True)
        l_d, _, _ = bigvsan_discriminator_loss(y_rs, y_gs)
        l_d.backward()
        disc.normalize_san_weights()
        self.assertTrue(torch.isfinite(l_d))

        with torch.no_grad():
            _, f_rs = disc.forward_single(wav, san_training=False, return_fmaps=True)
        y_gs2, f_gs = disc.forward_single(fake, san_training=False, return_fmaps=True)
        l_g, _ = bigvsan_generator_loss(y_gs2)
        l_fm = relative_feature_loss(f_rs, f_gs)
        l_env = SubbandEnvelopeLoss(sample_rate=sr)(fake, wav)
        l_hpv = HarmonicPeakValleyLoss(sample_rate=sr, hop_length=hop)(fake, wav, f0)
        total = l_g + l_fm + l_env + l_hpv
        total.backward()
        self.assertTrue(torch.isfinite(total))
        self.assertIsNotNone(fake.grad)

        # 4. Backward compatibility: legacy v0.1.0 checkpoint dict without V5 flags loads cleanly
        m_old = HSVocoder(VocoderConfig(sample_rate=24000, ref_sample_rate=24000, n_mels=64, mel_n_fft=1024, mel_win_length=960, hop_in=240, hop_dec=120, win_dec=480, n_fft_dec=1024, n_erb_bands=64, erb_2d_bins=32, hidden_dim=32, n_enc_layers=2, n_dec_1d_layers=1, n_spec_2d_layers=1, spec_2d_channels=16, pitch_head_dim=32, pitch_head_layers=2, spec_2d_causal_norm=False, use_soft_limiter=False)).eval()
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "legacy.pth"
            cfg_dict = m_old.config.to_dict()
            cfg_dict.pop("spec_2d_causal_norm")
            cfg_dict.pop("use_soft_limiter")
            torch.save({"architecture": "hsvocoder", "version": "1.0", "config": cfg_dict, "weight": m_old.state_dict()}, str(p))
            loaded = HSVocoder.from_package(p)
            self.assertFalse(loaded.config.spec_2d_causal_norm)
            self.assertFalse(loaded.config.use_soft_limiter)


if __name__ == "__main__":
    unittest.main(verbosity=2)
