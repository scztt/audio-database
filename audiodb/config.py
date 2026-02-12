"""Configuration constants and utilities."""

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict

AUDIO_EXTS = {'.wav', '.aiff', '.aif', '.flac', '.mp3', '.ogg'}
SIDECAR_EXTS = ('.audiodb.msgpack', '.msgpack', '.json')  # preference order
DATA_DIR = Path('data')

# All models share this base resolution (ARCHITECTURE.md §Analysis Layer)
BASE_WINDOW = 1.0   # seconds
BASE_HOP = 0.5      # seconds
BASE_SR = 16000      # sample rate

# Per-model settings. Generic (window, hop, sample_rate) are shared.
# Model-specific settings go in the model's dict.
MODEL_CONFIGS: Dict[str, Dict[str, Any]] = {
    'vggish': {
        'sample_rate': BASE_SR,
        'window': BASE_WINDOW,
        'hop': BASE_HOP,
    },
    'mel': {
        'sample_rate': BASE_SR,
        'window': BASE_WINDOW,
        'hop': BASE_HOP,
        'n_fft': 1024,
        'mel_hop': 256,
        'n_mels': 128,
    },
}

# Time scales for multi-scale indexes (ARCHITECTURE.md §Database Layer)
TIME_SCALES = ['1s', '2s', '6s']
TIME_SCALE_SECONDS = {'1s': 1.0, '2s': 2.0, '6s': 6.0}

# Temporal modes for each scale
TEMPORAL_MODES = ['average', 'concat2']


def model_settings_hash(model_name: str) -> str:
    """Compute settings hash for a specific model."""
    config = MODEL_CONFIGS.get(model_name)
    if config is None:
        raise ValueError(f"Unknown model: {model_name}")
    settings = {'model': model_name, **config}
    raw = json.dumps(settings, sort_keys=True).encode('utf-8')
    return hashlib.md5(raw).hexdigest()


def compute_settings_hash(settings: Dict[str, Any]) -> str:
    """Legacy: compute hash from arbitrary settings dict."""
    relevant = json.dumps(settings, sort_keys=True).encode('utf-8')
    return hashlib.md5(relevant).hexdigest()


def compute_file_modtime(filepath: Path) -> float:
    return os.path.getmtime(filepath)


def load_config(config_path: str = 'config.toml') -> Dict[str, Any]:
    """Load TOML config file. Used by daemon/server for port settings."""
    import toml
    return toml.load(config_path)
