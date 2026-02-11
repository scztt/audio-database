"""Configuration loading and constants."""

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict

import toml

AUDIO_EXTS = {'.wav', '.aiff', '.aif', '.flac', '.mp3'}
SIDECAR_EXTS = ('.msgpack', '.json')  # preference order
DATA_DIR = Path('data')


def load_config(config_path: str = 'config.toml') -> Dict[str, Any]:
    return toml.load(config_path)


def compute_settings_hash(settings: Dict[str, Any]) -> str:
    relevant = json.dumps(settings, sort_keys=True).encode('utf-8')
    return hashlib.md5(relevant).hexdigest()


def compute_file_modtime(filepath: Path) -> float:
    return os.path.getmtime(filepath)
