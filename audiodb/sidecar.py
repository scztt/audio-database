"""Sidecar file I/O — msgpack and JSON support.

Sidecar v2 format:
{
    "version": 2,
    "file": "foo.wav",
    "file_mtime": 1707000000,
    "analyses": {
        "vggish": {settings_hash, sample_rate, window, hop, dim, vectors, starts, ends},
        "mel":    {settings_hash, sample_rate, window, hop, dim, vectors, starts, ends},
    }
}

v1 format (legacy, auto-upgraded on read):
{
    "file_modtime": ..., "settings_hash": ...,
    "features": [{start, end, feature}, ...], "audio_file": "..."
}
"""

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import msgpack

from .config import AUDIO_EXTS, SIDECAR_EXTS, compute_file_modtime

log = logging.getLogger(__name__)


# --- Path helpers ---

def sidecar_path(audio_path: Path) -> Path:
    """Return the preferred sidecar path for writing (v2 naming)."""
    return audio_path.with_suffix(audio_path.suffix + '.audiodb.msgpack')


def find_sidecar(audio_path: Path) -> Optional[Path]:
    """Find existing sidecar in preference order."""
    for ext in SIDECAR_EXTS:
        p = audio_path.with_suffix(audio_path.suffix + ext)
        if p.exists():
            return p
    return None


# --- Read / Write ---

def read_sidecar(path: Path) -> Dict[str, Any]:
    """Read a sidecar file, auto-upgrading v1 to v2 format."""
    if path.suffix == '.msgpack':
        with open(path, 'rb') as f:
            data = msgpack.unpack(f, raw=False)
    else:
        with open(path, 'r') as f:
            data = json.load(f)

    # Auto-upgrade v1 -> v2
    if 'version' not in data:
        data = _upgrade_v1_to_v2(data)

    return data


def _upgrade_v1_to_v2(v1: Dict[str, Any]) -> Dict[str, Any]:
    """Convert v1 sidecar format to v2."""
    features = v1.get('features', [])

    # Convert [{start, end, feature}, ...] to parallel arrays
    vectors = []
    starts = []
    ends = []
    for f in features:
        if isinstance(f, dict) and 'feature' in f:
            vectors.append(f['feature'])
            starts.append(f['start'])
            ends.append(f['end'])

    analysis = {
        'settings_hash': v1.get('settings_hash', ''),
        'sample_rate': 16000,
        'window': 5.0,  # v1 default was 5s windows
        'hop': 2.5,     # v1 default was 2.5s hop
        'dim': len(vectors[0]) if vectors else 128,
        'vectors': vectors,
        'starts': starts,
        'ends': ends,
    }

    return {
        'version': 2,
        'file': v1.get('audio_file', ''),
        'file_mtime': v1.get('file_modtime', 0),
        'analyses': {
            'vggish': analysis,
        },
    }


def write_sidecar(path: Path, data: Dict[str, Any]):
    """Write a v2 sidecar file."""
    if 'version' not in data:
        data['version'] = 2

    if path.suffix == '.msgpack':
        with open(path, 'wb') as f:
            msgpack.pack(data, f, use_bin_type=True)
    else:
        with open(path, 'w') as f:
            json.dump(data, f)


def update_sidecar(audio_path: Path, model_name: str,
                   analysis_result: Dict[str, Any]):
    """Merge a single model's analysis into the sidecar.

    Creates a new sidecar if none exists. Preserves other models' data.
    """
    sc = find_sidecar(audio_path)
    if sc is not None:
        data = read_sidecar(sc)
    else:
        data = {
            'version': 2,
            'file': str(audio_path),
            'file_mtime': compute_file_modtime(audio_path),
            'analyses': {},
        }

    # Update file mtime
    data['file_mtime'] = compute_file_modtime(audio_path)
    data['file'] = str(audio_path)

    # Merge this model's analysis
    data['analyses'][model_name] = analysis_result

    # Write to preferred path (may differ from where we read if upgrading)
    out_path = sidecar_path(audio_path)
    write_sidecar(out_path, data)

    # Clean up old sidecar if we wrote to a new path
    if sc is not None and sc != out_path and sc.exists():
        try:
            sc.unlink()
        except OSError:
            pass

    return out_path


# --- Analysis checks ---

def should_analyze(audio_path: Path, model_name: str,
                   settings_hash: str) -> bool:
    """Check if a specific model needs (re)analysis for this file.

    Returns True if:
    - No sidecar exists
    - Model not in sidecar
    - Settings hash changed for this model
    - Audio file is newer than sidecar
    - Model has no vectors
    """
    sidecar = find_sidecar(audio_path)
    if sidecar is None:
        return True
    try:
        data = read_sidecar(sidecar)
        analyses = data.get('analyses', {})

        if model_name not in analyses:
            return True

        model_data = analyses[model_name]
        if model_data.get('settings_hash') != settings_hash:
            return True

        # Check file modification time
        cur_mtime = compute_file_modtime(audio_path)
        if data.get('file_mtime', 0) != cur_mtime:
            return True

        # Check for empty analysis
        vectors = model_data.get('vectors', [])
        if not vectors:
            return True

        return False
    except Exception:
        return True


def models_needing_analysis(audio_path: Path,
                            model_hashes: Dict[str, str]) -> List[str]:
    """Return list of model names that need analysis for this file."""
    return [
        model for model, hash_ in model_hashes.items()
        if should_analyze(audio_path, model, hash_)
    ]


# --- File discovery ---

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
    return sorted(audio_files)


def all_sidecars(root: str) -> List[Path]:
    """Find all sidecar files under root. Prefers newer formats."""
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
                        if audio_stem not in seen_audio or sc_ext == '.audiodb.msgpack':
                            seen_audio[audio_stem] = full
                        break
    return list(seen_audio.values())
