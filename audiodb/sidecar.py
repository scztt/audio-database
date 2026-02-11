"""Sidecar file I/O — msgpack and JSON support."""

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import msgpack

from .config import AUDIO_EXTS, SIDECAR_EXTS, compute_file_modtime


def sidecar_path(audio_path: Path) -> Path:
    """Return the preferred (msgpack) sidecar path for writing."""
    return audio_path.with_suffix(audio_path.suffix + '.msgpack')


def find_sidecar(audio_path: Path) -> Optional[Path]:
    """Find existing sidecar in preference order (msgpack > json)."""
    for ext in SIDECAR_EXTS:
        p = audio_path.with_suffix(audio_path.suffix + ext)
        if p.exists():
            return p
    return None


def read_sidecar(path: Path) -> Dict[str, Any]:
    """Read a sidecar file (msgpack or json) based on extension."""
    if path.suffix == '.msgpack':
        with open(path, 'rb') as f:
            return msgpack.unpack(f, raw=False)
    else:
        with open(path, 'r') as f:
            return json.load(f)


def write_sidecar(path: Path, data: Dict[str, Any]):
    """Write a sidecar file (msgpack or json) based on extension."""
    if path.suffix == '.msgpack':
        with open(path, 'wb') as f:
            msgpack.pack(data, f, use_bin_type=True)
    else:
        with open(path, 'w') as f:
            json.dump(data, f)


def should_analyze(audio_path: Path, settings_hash: str) -> bool:
    """Check if a file needs (re)analysis based on sidecar state."""
    sidecar = find_sidecar(audio_path)
    if sidecar is None:
        return True
    try:
        data = read_sidecar(sidecar)
        prev_mtime = data.get('file_modtime', None)
        prev_settings = data.get('settings_hash', None)
        cur_mtime = compute_file_modtime(audio_path)
        if prev_mtime != cur_mtime or prev_settings != settings_hash:
            return True
        if 'features' not in data or not data['features']:
            return True
        return False
    except Exception:
        return True


def find_audio_files(root: str) -> List[Path]:
    """Walk directory tree and find all audio files."""
    audio_files = []
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            if fn.startswith('.'):
                continue
            ext = Path(fn).suffix.lower()
            if ext in AUDIO_EXTS:
                audio_files.append(Path(dirpath) / fn)
    return audio_files


def all_sidecars(root: str) -> List[Path]:
    """Find all sidecar files under root. Prefers msgpack over json."""
    seen_audio = {}
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            fn_lower = fn.lower()
            for sc_ext in SIDECAR_EXTS:
                for audio_ext in AUDIO_EXTS:
                    suffix = audio_ext + sc_ext
                    if fn_lower.endswith(suffix):
                        full = Path(dirpath) / fn
                        audio_stem = str(full)[:-len(sc_ext)]
                        if audio_stem not in seen_audio or sc_ext == '.msgpack':
                            seen_audio[audio_stem] = full
                        break
    return list(seen_audio.values())
