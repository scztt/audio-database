"""Async Analyzer agent — VGGish analysis with progress callbacks."""

import asyncio
import gc
import glob
import logging
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .config import compute_file_modtime, compute_settings_hash, load_config
from .features.vggish import analyze_audio_file
from .sidecar import (
    find_audio_files,
    should_analyze,
    sidecar_path,
    write_sidecar,
)

log = logging.getLogger(__name__)

# Type for progress callbacks: (current, total, message)
ProgressCallback = Optional[Callable[[int, int, str], None]]


async def analyze_files(
    paths: List[Path],
    settings: Dict[str, Any],
    re_analyze: bool = False,
    on_progress: ProgressCallback = None,
    on_file_done: Optional[Callable[[Path, int], None]] = None,
) -> Dict[str, Any]:
    """Analyze a list of audio files, writing msgpack sidecars.

    Args:
        paths: Audio file paths to analyze.
        settings: Config dict (window_size, hop_size, etc.).
        re_analyze: Force re-analysis even if sidecar exists.
        on_progress: Called with (current, total, filename).
        on_file_done: Called with (path, n_features) after each file.

    Returns:
        Dict with 'analyzed' count and 'skipped' count.
    """
    settings_hash = compute_settings_hash(settings)
    total = len(paths)
    analyzed = 0
    skipped = 0

    for i, fpath in enumerate(paths):
        if on_progress:
            on_progress(i, total, fpath.name)

        if not should_analyze(fpath, settings_hash) and not re_analyze:
            skipped += 1
            continue

        try:
            features = await asyncio.to_thread(
                analyze_audio_file, fpath, settings,
            )
            sc = sidecar_path(fpath)
            info = {
                'file_modtime': compute_file_modtime(fpath),
                'settings_hash': settings_hash,
                'features': features,
                'audio_file': str(fpath),
            }
            write_sidecar(sc, info)

            if on_file_done:
                on_file_done(fpath, len(features))

            if not features:
                log.warning("%s produced no features", fpath)

            analyzed += 1
            del features
        except Exception as e:
            log.error("Error analyzing %s: %s", fpath, e)
            continue

        gc.collect()

    if on_progress:
        on_progress(total, total, "done")

    return {'analyzed': analyzed, 'skipped': skipped, 'total': total}


async def analyze_folder(
    folder: str,
    settings: Dict[str, Any],
    re_analyze: bool = False,
    on_progress: ProgressCallback = None,
    on_file_done: Optional[Callable[[Path, int], None]] = None,
) -> Dict[str, Any]:
    """Find all audio files in a folder and analyze them."""
    paths = find_audio_files(folder)
    log.info("Found %d audio files in %s", len(paths), folder)
    return await analyze_files(
        paths, settings, re_analyze=re_analyze,
        on_progress=on_progress, on_file_done=on_file_done,
    )


async def analyze_glob(
    pattern: str,
    settings: Dict[str, Any],
    re_analyze: bool = False,
    on_progress: ProgressCallback = None,
    on_file_done: Optional[Callable[[Path, int], None]] = None,
) -> Dict[str, Any]:
    """Resolve a glob pattern and analyze matching audio files."""
    from .config import AUDIO_EXTS
    matched = sorted(glob.glob(pattern, recursive=True))
    paths = [
        Path(p) for p in matched
        if Path(p).suffix.lower() in AUDIO_EXTS
    ]
    log.info("Glob '%s' matched %d audio files", pattern, len(paths))
    return await analyze_files(
        paths, settings, re_analyze=re_analyze,
        on_progress=on_progress, on_file_done=on_file_done,
    )
