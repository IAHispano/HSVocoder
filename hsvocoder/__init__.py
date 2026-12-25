"""HSVocoder: Standalone multi-rate harmonic-spectral neural vocoder."""

from __future__ import annotations

from pathlib import Path
from typing import Union

from hsvocoder.discriminators import (
    DualDomainDiscriminator,
    MultiDomainSANDiscriminator,
    SANConv2d,
)
from hsvocoder.glottal_losses import (
    GlottalCycleEnvelopeLoss,
    HarmonicPeakValleyLoss,
    PhaseAlignedSpectralLoss,
    align_fundamental_phase,
)
from hsvocoder.losses import (
    SubbandEnvelopeLoss,
    VocoderLoss,
    bigvsan_discriminator_loss,
    bigvsan_generator_loss,
    compute_sub_f0_noise_loss,
    discriminator_loss,
    feature_loss,
    generator_loss,
    pitch_head_loss,
    relative_feature_loss,
)
from hsvocoder.mel import MelFrontend, mel_filterbank, mel_frequencies
from hsvocoder.model import HSVocoder, VocoderConfig
from hsvocoder.source import BandlimitedSourceGenerator, bandlimited_pulse
from hsvocoder.spectral import CausalFreqGroupNorm, soft_headroom_limit
from hsvocoder.streaming import HSVocoderStreamer

__version__ = "0.2.0"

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


# Backward-compatible aliases
HSVCVocoder = HSVocoder
HSVCVocoderStreamer = HSVocoderStreamer

__all__ = [
    "__version__",
    "VocoderConfig",
    "HSVocoder",
    "MelFrontend",
    "HSVocoderStreamer",
    "HSVCVocoder",
    "HSVCVocoderStreamer",
    "BandlimitedSourceGenerator",
    "bandlimited_pulse",
    "CausalFreqGroupNorm",
    "soft_headroom_limit",
    "DualDomainDiscriminator",
    "MultiDomainSANDiscriminator",
    "SANConv2d",
    "VocoderLoss",
    "SubbandEnvelopeLoss",
    "HarmonicPeakValleyLoss",
    "PhaseAlignedSpectralLoss",
    "GlottalCycleEnvelopeLoss",
    "align_fundamental_phase",
    "compute_sub_f0_noise_loss",
    "pitch_head_loss",
    "discriminator_loss",
    "generator_loss",
    "feature_loss",
    "bigvsan_discriminator_loss",
    "bigvsan_generator_loss",
    "relative_feature_loss",
    "mel_filterbank",
    "mel_frequencies",
    "load_config",
]
