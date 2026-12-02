"""Unified vocoder runner adapters for HSVC-Vocoder, Vocos, BigVGAN v2, HiFi-GAN, and Wavehax."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from hsvc_vocoder import HSVCVocoder, load_config
from hsvc_vocoder.train import _resample_audio, extract_f0_fast


class VocoderRunner(ABC):
    """Common interface for copy-synthesis vocoder benchmarking."""

    name: str
    sample_rate: int
    param_count: int

    @abstractmethod
    def copy_synthesize(self, wav: np.ndarray, orig_sr: int) -> np.ndarray:
        """Resample ``wav`` to ``self.sample_rate``, extract features, and synthesize waveform."""


class HSVCVocoderRunner(VocoderRunner):
    """Runner for ``HSVCVocoder`` in either Mel-only (drop-in) or Mel+F0 mode."""

    def __init__(
        self,
        checkpoint: Optional[str] = None,
        config: str = "48k_base",
        mode: str = "mel_only",
        target_sr: Optional[int] = None,
        device: str = "cpu",
        reduce_artifacts: bool = True,
    ):
        assert mode in ("mel_only", "mel_f0"), f"Unknown mode: {mode}"
        self.mode = mode
        self.device = device
        self.reduce_artifacts = reduce_artifacts
        if checkpoint is not None:
            self.model = HSVCVocoder.from_package(checkpoint, device=device, target_sr=target_sr)
        else:
            cfg = load_config(config)
            self.model = HSVCVocoder(cfg).to(device).eval()
            if target_sr is not None and int(target_sr) != cfg.sample_rate:
                self.model.adapt_sample_rate(int(target_sr))
        self.mel_fn = self.model.build_mel_frontend().to(device)
        self.ref_sr = self.model.config.ref_sample_rate
        self.sample_rate = self.model.config.sample_rate
        self.param_count = self.model.count_parameters(trainable_only=False)
        sr_tag = f"{self.sample_rate // 1000}k" if self.sample_rate % 1000 == 0 else f"{self.sample_rate / 1000:.1f}k"
        self.name = f"HSVC-Vocoder ({config}, {mode}, {sr_tag})"

    @torch.inference_mode()
    def copy_synthesize(self, wav: np.ndarray, orig_sr: int) -> np.ndarray:
        wav_ref = _resample_audio(wav, orig_sr, self.ref_sr)
        w_t = torch.from_numpy(wav_ref).unsqueeze(0).to(self.device)
        mel, energy_db = self.mel_fn(w_t)
        if self.mode == "mel_f0":
            hop = int(round(self.ref_sr / 100.0))
            f0_np, vuv_np = extract_f0_fast(wav_ref, self.ref_sr, hop)
            T = mel.shape[-1]
            f0_t = torch.from_numpy(f0_np[:T]).unsqueeze(0).to(self.device)
            vuv_t = torch.from_numpy(vuv_np[:T]).unsqueeze(0).to(self.device)
            out = self.model(mel, f0=f0_t, vuv=vuv_t, energy_db=energy_db, reduce_artifacts=self.reduce_artifacts)
        else:
            out = self.model(mel, reduce_artifacts=self.reduce_artifacts)
        return out[0, 0].cpu().float().numpy()


class VocosRunner(VocoderRunner):
    """Adapter for Vocos pretrained checkpoints (e.g. ``charactr/vocos-mel-24khz``)."""

    def __init__(self, repo_id: str = "charactr/vocos-mel-24khz", device: str = "cpu"):
        try:
            from vocos import Vocos
        except ImportError as exc:
            raise ImportError("Install Vocos baseline with: pip install vocos") from exc
        self.device = device
        self.model = Vocos.from_pretrained(repo_id).to(device).eval()
        self.sample_rate = int(getattr(self.model.feature_extractor, "sample_rate", 24000))
        self.param_count = sum(p.numel() for p in self.model.parameters())
        self.name = f"Vocos ({repo_id.split('/')[-1]})"

    @torch.inference_mode()
    def copy_synthesize(self, wav: np.ndarray, orig_sr: int) -> np.ndarray:
        wav_sr = _resample_audio(wav, orig_sr, self.sample_rate)
        x = torch.from_numpy(wav_sr).unsqueeze(0).to(self.device)
        out = self.model(x)
        return out[0].cpu().float().numpy()


class BigVGANRunner(VocoderRunner):
    """Adapter for NVIDIA BigVGAN v2 checkpoints (24 kHz / 44.1 kHz)."""

    def __init__(
        self,
        repo_id: str = "nvidia/bigvgan_v2_44khz_128band_512x",
        device: str = "cpu",
    ):
        try:
            import bigvgan
            from meldataset import get_mel_spectrogram
        except ImportError as exc:
            raise ImportError(
                "Install NVIDIA BigVGAN v2 from https://github.com/NVIDIA/BigVGAN (pip install bigvgan)."
            ) from exc
        self.device = device
        self._get_mel = get_mel_spectrogram
        self.model = bigvgan.BigVGAN.from_pretrained(repo_id, use_cuda_kernel=False).to(device).eval()
        self.model.remove_weight_norm()
        self.sample_rate = int(self.model.h.sampling_rate)
        self.param_count = sum(p.numel() for p in self.model.parameters())
        self.name = f"BigVGAN-v2 ({repo_id.split('/')[-1]})"

    @torch.inference_mode()
    def copy_synthesize(self, wav: np.ndarray, orig_sr: int) -> np.ndarray:
        wav_sr = _resample_audio(wav, orig_sr, self.sample_rate)
        x = torch.from_numpy(wav_sr).unsqueeze(0)
        mel = self._get_mel(x, self.model.h).to(self.device)
        out = self.model(mel)
        return out[0, 0].cpu().float().numpy()


class HiFiGANRunner(VocoderRunner):
    """Adapter for SpeechBrain / HuggingFace HiFi-GAN baseline."""

    def __init__(self, source: str = "speechbrain/tts-hifigan-libritts-16kHz", device: str = "cpu"):
        try:
            from speechbrain.inference.vocoders import HIFIGAN
        except ImportError as exc:
            raise ImportError("Install HiFi-GAN baseline with: pip install speechbrain") from exc
        self.device = device
        self.model = HIFIGAN.from_hparams(source=source, run_opts={"device": device})
        self.sample_rate = 22050 if "ljspeech" in source.lower() else 16000
        self.param_count = sum(p.numel() for p in self.model.mods.parameters())
        self.name = f"HiFi-GAN ({source.split('/')[-1]})"

    @torch.inference_mode()
    def copy_synthesize(self, wav: np.ndarray, orig_sr: int) -> np.ndarray:
        wav_sr = _resample_audio(wav, orig_sr, self.sample_rate)
        x = torch.from_numpy(wav_sr).unsqueeze(0).to(self.device)
        mel = self.model.encode_batch(x)
        out = self.model.decode_batch(mel)
        return out.squeeze().cpu().float().numpy()


class WavehaxRunner(VocoderRunner):
    """Adapter for Wavehax F0-conditioned neural vocoder checkpoints."""

    def __init__(self, checkpoint_dir: str, device: str = "cpu"):
        try:
            import wavehax
        except ImportError as exc:
            raise ImportError(
                "Install Wavehax baseline from https://github.com/kan-bayashi/wavehax or official repo."
            ) from exc
        self.device = device
        self.model = wavehax.load_model(Path(checkpoint_dir)).to(device).eval()
        self.sample_rate = int(getattr(self.model, "sample_rate", 24000))
        self.param_count = sum(p.numel() for p in self.model.parameters())
        self.name = f"Wavehax ({Path(checkpoint_dir).name})"

    @torch.inference_mode()
    def copy_synthesize(self, wav: np.ndarray, orig_sr: int) -> np.ndarray:
        wav_sr = _resample_audio(wav, orig_sr, self.sample_rate)
        out = self.model.copy_synthesize(wav_sr, self.sample_rate)
        return np.asarray(out, dtype=np.float32)


def build_runner(spec: str, device: str = "cpu") -> VocoderRunner:
    """Build a runner from a CLI spec string.

    Examples:
        - ``hsvc:48k_base:mel_only`` or ``hsvc:/path/to/ckpt.pth:mel_f0:24000``
        - ``vocos:charactr/vocos-mel-24khz``
        - ``bigvgan:nvidia/bigvgan_v2_44khz_128band_512x``
        - ``hifigan:speechbrain/tts-hifigan-libritts-16kHz``
        - ``wavehax:/path/to/wavehax_ckpt``
    """
    parts = spec.split(":")
    kind = parts[0].lower()
    if kind == "hsvc":
        arg1 = parts[1] if len(parts) > 1 else "48k_base"
        mode = parts[2] if len(parts) > 2 else "mel_only"
        target_sr = int(parts[3]) if len(parts) > 3 else None
        if Path(arg1).is_file():
            return HSVCVocoderRunner(checkpoint=arg1, mode=mode, target_sr=target_sr, device=device)
        return HSVCVocoderRunner(checkpoint=None, config=arg1, mode=mode, target_sr=target_sr, device=device)
    if kind == "vocos":
        repo = ":".join(parts[1:]) if len(parts) > 1 else "charactr/vocos-mel-24khz"
        return VocosRunner(repo_id=repo, device=device)
    if kind == "bigvgan":
        repo = ":".join(parts[1:]) if len(parts) > 1 else "nvidia/bigvgan_v2_44khz_128band_512x"
        return BigVGANRunner(repo_id=repo, device=device)
    if kind == "hifigan":
        repo = ":".join(parts[1:]) if len(parts) > 1 else "speechbrain/tts-hifigan-libritts-16kHz"
        return HiFiGANRunner(source=repo, device=device)
    if kind == "wavehax":
        ckpt = ":".join(parts[1:])
        return WavehaxRunner(checkpoint_dir=ckpt, device=device)
    raise ValueError(f"Unsupported runner spec: {spec}")
