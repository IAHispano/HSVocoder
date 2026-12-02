"""HSVC-Vocoder: Standalone multi-rate harmonic-spectral neural vocoder."""

from __future__ import annotations

from pathlib import Path
from typing import Union

from hsvc_vocoder.discriminators import DualDomainDiscriminator
from hsvc_vocoder.losses import (
    VocoderLoss,
    compute_sub_f0_noise_loss,
    discriminator_loss,
    feature_loss,
    generator_loss,
    pitch_head_loss,
)
from hsvc_vocoder.mel import MelFrontend, mel_filterbank, mel_frequencies
from hsvc_vocoder.model import HSVCVocoder, VocoderConfig
from hsvc_vocoder.source import BandlimitedSourceGenerator, bandlimited_pulse
from hsvc_vocoder.streaming import HSVCVocoderStreamer

__version__ = "0.1.0"

_CONFIG_DIR = Path(__file__).resolve().parent / "configs"


def load_config(name_or_path: Union[str, Path]) -> VocoderConfig:
    """Load a built-in preset (``48k_base``, ``48k_small``, ``24k_base``) or JSON file path."""
    p = Path(name_or_path)
    if p.is_file():
        return VocoderConfig.from_json(p)
    preset = _CONFIG_DIR / f"{name_or_path}.json"
    if preset.is_file():
        return VocoderConfig.from_json(preset)
    available = sorted(f.stem for f in _CONFIG_DIR.glob("*.json"))
    raise FileNotFoundError(f"Unknown config '{name_or_path}'. Available presets: {available}")


__all__ = [
    "__version__",
    "VocoderConfig",
    "HSVCVocoder",
    "MelFrontend",
    "HSVCVocoderStreamer",
    "BandlimitedSourceGenerator",
    "bandlimited_pulse",
    "DualDomainDiscriminator",
    "VocoderLoss",
    "compute_sub_f0_noise_loss",
    "pitch_head_loss",
    "discriminator_loss",
    "generator_loss",
    "feature_loss",
    "mel_filterbank",
    "mel_frequencies",
    "load_config",
]
