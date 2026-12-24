"""Central configuration. Every value can be overridden with an environment variable."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

try:  # optional .env support
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except Exception:  # pragma: no cover
    pass


def _env(name: str, default):
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    if isinstance(default, bool):
        return raw.lower() in {"1", "true", "yes", "on"}
    return type(default)(raw)


@dataclass
class AudioConfig:
    sr: int = 22050
    clip_seconds: float = 5.0
    n_fft: int = 1024
    hop: int = 256
    n_mels: int = 64
    fmin: float = 200.0
    fmax: float = 10000.0
    bandpass_low: float = 250.0
    bandpass_high: float = 10000.0
    gate_db: float = _env("FD_GATE_DB", 6.0)  # spectral gate threshold above noise floor
    gate_floor: float = 0.08  # residual gain for gated bins
    nmf_components: int = 5  # sources searched for in each clip (overlapping calls)
    min_source_share: float = 0.10  # ignore separated sources below this energy share
    silence_rms: float = 0.004  # below this after gating = no signal


@dataclass
class OpenSetConfig:
    # novelty = distance to nearest known centroid / that class's calibrated radius
    known_max_novelty: float = _env("FD_KNOWN_MAX_NOVELTY", 1.0)
    new_min_novelty: float = _env("FD_NEW_MIN_NOVELTY", 1.1)
    image_new_min_novelty: float = _env("FD_IMAGE_NEW_MIN_NOVELTY", 1.25)
    known_min_prob: float = _env("FD_KNOWN_MIN_PROB", 0.55)
    noise_max_bio_prob: float = _env("FD_NOISE_MAX_BIO", 0.35)
    image_noise_max_bio_prob: float = _env("FD_IMAGE_NOISE_MAX_BIO", 0.6)  # vegetation motion is a frequent false trigger
    radius_percentile: float = 95.0
    pca_dims: int = 16
    use_cosine_hybrid: bool = False
    temperature: float = 1.0


@dataclass
class LLMConfig:
    provider: str = _env("LLM_PROVIDER", "anthropic")  # anthropic | openai | none
    api_key: str = _env("LLM_API_KEY", "")
    base_url: str = _env("LLM_BASE_URL", "")
    model: str = _env("LLM_MODEL", "")
    use_fallbacks: bool = _env("LLM_ANTHROPIC_FALLBACKS", True)
    max_tokens: int = _env("LLM_MAX_TOKENS", 4000)

    @property
    def resolved_model(self) -> str:
        if self.model:
            return self.model
        return "claude-opus-5-5" if self.provider == "anthropic" else "gpt-4o-mini"

    @property
    def enabled(self) -> bool:
        if self.provider == "none":
            return False
        if self.provider == "anthropic":
            # the SDK can also pick up ANTHROPIC_API_KEY / `ant auth login`
            return bool(self.api_key or os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))
        return bool(self.api_key or os.environ.get("OPENAI_API_KEY"))


@dataclass
class Config:
    data_dir: Path = Path(_env("FD_DATA_DIR", str(ROOT / "data" / "demo")))
    out_dir: Path = Path(_env("FD_OUT_DIR", str(ROOT / "outputs")))
    audio: AudioConfig = field(default_factory=AudioConfig)
    openset: OpenSetConfig = field(default_factory=OpenSetConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    case_window_minutes: float = 3.0  # audio + image at the same site within this window form one case
    seed: int = 7


def get_config(**overrides) -> Config:
    cfg = Config()
    for k, v in overrides.items():
        if v is not None:
            setattr(cfg, k, Path(v) if k.endswith("_dir") else v)
    return cfg
