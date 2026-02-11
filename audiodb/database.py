"""Async AudioDatabase — FAISS index management and search.

This is the single backend that owns all business logic.
Frontends (OSC, CLI) should only parse input, call methods here, and format output.
"""

import asyncio
import gc
import glob as globmod
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from .config import (
    AUDIO_EXTS, compute_file_modtime,
    compute_settings_hash, load_config,
)
from .features.vggish import analyze_audio_file, feature_for_time
from .sidecar import (
    all_sidecars,
    find_audio_files,
    find_sidecar,
    read_sidecar,
    sidecar_path,
    should_analyze,
    write_sidecar,
)

log = logging.getLogger(__name__)

# Type for progress callbacks: (current, total, message)
ProgressCallback = Optional[Callable[[int, int, str], None]]


class AudioDatabase:
    """Async FAISS-backed audio similarity database.

    This is the single backend for all operations. Frontends (CLI, OSC)
    delegate here — they should contain no business logic of their own.
    """

    CACHE_DIR = '.audiodb'

    def __init__(self, index_dir: str = 'data', config_path: str = 'config.toml'):
        self.index_dir = Path(index_dir)
        self.config_path = config_path
        self._settings: Optional[Dict[str, Any]] = None
        self.index = None  # faiss.Index, lazy-imported
        self.files: List[str] = []
        self.file_idx: Optional[np.ndarray] = None
        self.start: Optional[np.ndarray] = None
        self.end: Optional[np.ndarray] = None

    @property
    def settings(self) -> Dict[str, Any]:
        if self._settings is None:
            self._settings = load_config(self.config_path)
        return self._settings

    @property
    def n_vectors(self) -> int:
        return self.index.ntotal if self.index else 0

    @property
    def n_files(self) -> int:
        return len(self.files)

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            'n_vectors': self.n_vectors,
            'n_files': self.n_files,
            'index_type': 'IndexFlatIP',
            'index_dir': str(self.index_dir),
        }

    # --- Load / Save ---

    async def load(self) -> bool:
        """Load FAISS index + metadata from disk."""
        return await asyncio.to_thread(self._load_sync)

    def _load_sync(self) -> bool:
        faiss_path = self.index_dir / 'audio.faiss'
        if not faiss_path.exists():
            log.warning("No FAISS index at %s", faiss_path)
            return False
        return self._load_from(self.index_dir)

    def _load_from(self, d: Path) -> bool:
        faiss_path = d / 'audio.faiss'
        if not faiss_path.exists():
            return False

        t0 = time.time()
        import faiss
        self.index = faiss.read_index(str(faiss_path))
        meta = np.load(str(d / 'audio_meta.npz'))
        with open(str(d / 'audio_files.json'), 'r') as f:
            self.files = json.load(f)
        self.file_idx = meta['file_idx']
        self.start = meta['start']
        self.end = meta['end']

        elapsed = time.time() - t0
        log.info(
            "Loaded index from %s: %d vectors, %d files in %.3fs",
            d, self.n_vectors, self.n_files, elapsed,
        )
        return True

    async def reload(self):
        """Reload index from disk."""
        await self.load()

    # --- Search ---

    async def search(self, query_vec: np.ndarray, top_k: int = 10,
                     skip_file: Optional[str] = None,
                     unique_files: bool = True) -> List[Dict[str, Any]]:
        """Search index with a 128-dim vector. Returns list of result dicts.

        Args:
            unique_files: If True, return only the best window per file.
        """
        if self.index is None:
            return []

        vec = query_vec.astype(np.float32)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        vec = vec.reshape(1, -1)

        # Over-fetch to account for deduplication — long recordings
        # can have hundreds of near-identical windows
        search_k = top_k * 100 if (skip_file or unique_files) else top_k
        scores, indices = self.index.search(
            vec, min(search_k, self.index.ntotal),
        )

        results = []
        seen_files = set()
        for idx, score in zip(indices[0], scores[0]):
            if idx < 0:
                continue
            fpath = self.files[self.file_idx[idx]]
            if skip_file and fpath == skip_file:
                continue
            if unique_files and fpath in seen_files:
                continue
            seen_files.add(fpath)
            results.append({
                'rank': len(results),
                'score': float(score),
                'file': fpath,
                'start': float(self.start[idx]),
                'end': float(self.end[idx]),
                'index_id': int(idx),
            })
            if len(results) >= top_k:
                break
        return results

    async def search_by_file(
        self, path: str, time_s: float,
        top_k: int = 10, skip_same: bool = True,
        unique_files: bool = True,
    ) -> List[Dict[str, Any]]:
        """Find similar sounds to a specific moment in a file.

        If the file hasn't been analyzed yet, analyzes it on-the-fly
        so SC can query arbitrary recordings without pre-indexing.

        Args:
            unique_files: If True, return only the best window per file.
        """
        sc = find_sidecar(Path(path))
        if sc is None:
            log.info("No sidecar for %s — analyzing on the fly", path)
            await self._analyze_one(path)
            sc = find_sidecar(Path(path))
            if sc is None:
                raise FileNotFoundError(
                    f"Could not analyze: {path}"
                )

        data = read_sidecar(sc)
        query_vec = feature_for_time(data['features'], time_s)
        if query_vec is None:
            raise ValueError(
                f"No feature at time {time_s}s in {path}"
            )

        skip_file = (
            data.get('audio_file', path) if skip_same else None
        )
        return await self.search(
            query_vec, top_k, skip_file=skip_file,
            unique_files=unique_files,
        )

    async def search_by_index(self, index_id: int,
                              top_k: int = 10) -> List[Dict[str, Any]]:
        """Search using a vector reconstructed from its index ID."""
        if self.index is None or index_id < 0 or index_id >= self.n_vectors:
            raise ValueError(f"Invalid index_id: {index_id}")
        vec = self.index.reconstruct(int(index_id))
        return await self.search(vec, top_k)

    async def random(self, count: int = 10) -> List[Dict[str, Any]]:
        """Return random entries from the index."""
        if self.index is None:
            return []
        ids = np.random.randint(0, self.index.ntotal, size=count)
        return [
            {
                'rank': i,
                'score': 0.0,
                'file': self.files[self.file_idx[idx]],
                'start': float(self.start[idx]),
                'end': float(self.end[idx]),
                'index_id': int(idx),
            }
            for i, idx in enumerate(ids)
        ]

    def get_vector(self, index_id: int) -> Optional[np.ndarray]:
        """Reconstruct a vector by its index ID."""
        if self.index is None or index_id < 0 or index_id >= self.n_vectors:
            return None
        return self.index.reconstruct(int(index_id))

    # --- Analyze ---

    async def _analyze_one(self, audio_path: str):
        """Analyze a single file and write its sidecar."""
        fpath = Path(audio_path)
        settings_hash = compute_settings_hash(self.settings)
        if not should_analyze(fpath, settings_hash):
            return
        features = await asyncio.to_thread(
            analyze_audio_file, fpath, self.settings,
        )
        sc = sidecar_path(fpath)
        info = {
            'file_modtime': compute_file_modtime(fpath),
            'settings_hash': settings_hash,
            'features': features,
            'audio_file': str(fpath),
        }
        write_sidecar(sc, info)

    async def analyze(
        self, folder: str,
        on_progress: ProgressCallback = None,
    ) -> Dict[str, Any]:
        """Analyze all audio files in a folder."""
        paths = find_audio_files(folder)
        total = len(paths)
        settings_hash = compute_settings_hash(self.settings)
        analyzed = 0

        for i, fpath in enumerate(paths):
            if on_progress:
                on_progress(i, total, fpath.name)
            if not should_analyze(fpath, settings_hash):
                continue
            try:
                await asyncio.to_thread(
                    self._analyze_one_sync, fpath, settings_hash,
                )
                analyzed += 1
            except Exception as e:
                log.error("Error analyzing %s: %s", fpath, e)
            gc.collect()

        if on_progress:
            on_progress(total, total, "done")
        return {
            'analyzed': analyzed,
            'total': total,
            'skipped': total - analyzed,
        }

    def _analyze_one_sync(self, fpath: Path, settings_hash: str):
        """Sync helper for single-file analysis."""
        features = analyze_audio_file(fpath, self.settings)
        sc = sidecar_path(fpath)
        info = {
            'file_modtime': compute_file_modtime(fpath),
            'settings_hash': settings_hash,
            'features': features,
            'audio_file': str(fpath),
        }
        write_sidecar(sc, info)

    # --- Build ---

    async def build(
        self, root: str,
        on_progress: ProgressCallback = None,
    ) -> Dict[str, Any]:
        """Build FAISS index from all sidecar files under root."""
        return await asyncio.to_thread(
            self._build_sync, root, on_progress,
        )

    def _build_sync(self, root: str,
                    on_progress: ProgressCallback = None) -> Dict[str, Any]:
        t0 = time.time()
        self.index_dir.mkdir(exist_ok=True)

        sidecars_list = all_sidecars(root)
        total = len(sidecars_list)
        log.info("Found %d sidecar files", total)

        all_vecs = []
        file_indices = []
        starts = []
        ends = []
        unique_files = []
        file_to_idx = {}

        for i, sc in enumerate(sidecars_list):
            if on_progress:
                on_progress(i, total, str(sc.name))
            try:
                data = read_sidecar(sc)
            except Exception:
                continue

            if 'features' not in data or not data['features']:
                continue
            if not isinstance(data['features'][0], dict):
                continue

            audio_file = data.get('audio_file', str(sc))
            if audio_file not in file_to_idx:
                file_to_idx[audio_file] = len(unique_files)
                unique_files.append(audio_file)
            fidx = file_to_idx[audio_file]

            for feat in data['features']:
                vec = np.asarray(feat['feature'], dtype=np.float32).flatten()
                norm = np.linalg.norm(vec)
                if norm > 0:
                    vec = vec / norm
                all_vecs.append(vec)
                file_indices.append(fidx)
                starts.append(feat['start'])
                ends.append(feat['end'])

        if on_progress:
            on_progress(total, total, "done")

        if not all_vecs:
            log.warning("No vectors found!")
            return {'n_vectors': 0, 'n_files': 0}

        X = np.stack(all_vecs).astype(np.float32)
        dim = X.shape[1]

        import faiss
        index = faiss.IndexFlatIP(dim)
        index.add(X)

        fi = np.array(file_indices, dtype=np.int32)
        st = np.array(starts, dtype=np.float32)
        en = np.array(ends, dtype=np.float32)

        # Save to explicit index_dir
        self._save_index_to(
            self.index_dir, index, unique_files, fi, st, en,
        )

        # Also cache at <root>/.audiodb/ for fast reload
        cache = Path(root) / self.CACHE_DIR
        if str(cache.resolve()) != str(self.index_dir.resolve()):
            self._save_index_to(
                cache, index, unique_files, fi, st, en,
            )

        # Update live state
        self.index = index
        self.files = unique_files
        self.file_idx = fi
        self.start = st
        self.end = en

        elapsed = time.time() - t0
        index_mb = os.path.getsize(
            str(self.index_dir / 'audio.faiss')
        ) / 1024 / 1024

        stats = {
            'n_vectors': X.shape[0],
            'n_files': len(unique_files),
            'dim': dim,
            'index_mb': index_mb,
            'build_time': elapsed,
        }
        log.info(
            "Index built: %d vectors, %d files in %.1fs",
            stats['n_vectors'], stats['n_files'], elapsed,
        )
        return stats

    @staticmethod
    def _save_index_to(d, index, files, file_idx, start, end):
        """Write FAISS index + metadata to a directory."""
        d = Path(d)
        d.mkdir(parents=True, exist_ok=True)
        import faiss
        faiss.write_index(index, str(d / 'audio.faiss'))
        np.savez(
            str(d / 'audio_meta.npz'),
            file_idx=file_idx, start=start, end=end,
        )
        with open(str(d / 'audio_files.json'), 'w') as f:
            json.dump(files, f)

    # --- Add to live index ---

    async def add(
        self, pattern: str,
        on_progress: ProgressCallback = None,
    ) -> Dict[str, Any]:
        """Add file or glob to the live index (analyze first if needed).

        This is the unified entry point — figures out glob vs single file.
        """
        if '*' in pattern or '?' in pattern:
            return await self._add_glob(pattern, on_progress)
        else:
            return await self._add_one(pattern, on_progress)

    async def _add_one(
        self, audio_path: str,
        on_progress: ProgressCallback = None,
    ) -> Dict[str, Any]:
        """Analyze a single file and add its vectors to the live index."""
        return await asyncio.to_thread(
            self._add_one_sync, audio_path, on_progress,
        )

    def _add_one_sync(
        self, audio_path: str,
        on_progress: ProgressCallback = None,
    ) -> Dict[str, Any]:
        settings_hash = compute_settings_hash(self.settings)
        fpath = Path(audio_path)

        if should_analyze(fpath, settings_hash):
            if on_progress:
                on_progress(0, 1, f"analyzing {fpath.name}")
            features = analyze_audio_file(fpath, self.settings)
            sc = sidecar_path(fpath)
            info = {
                'file_modtime': compute_file_modtime(fpath),
                'settings_hash': settings_hash,
                'features': features,
                'audio_file': str(fpath),
            }
            write_sidecar(sc, info)
        else:
            sc = find_sidecar(fpath)
            if sc is None:
                return {'error': 'no sidecar', 'n_added': 0}
            info = read_sidecar(sc)
            features = info.get('features', [])

        if not features:
            return {'error': 'no features', 'n_added': 0}

        audio_file = info.get('audio_file', audio_path)
        self._ingest_vectors(audio_file, features)

        if on_progress:
            on_progress(1, 1, "done")

        return {
            'file': audio_file,
            'n_added': len(features),
            'n_total': self.n_vectors,
        }

    async def _add_glob(
        self, pattern: str,
        on_progress: ProgressCallback = None,
    ) -> Dict[str, Any]:
        """Resolve glob, analyze, and add all matching files."""
        paths = sorted(globmod.glob(pattern, recursive=True))
        audio_paths = [
            p for p in paths
            if Path(p).suffix.lower() in AUDIO_EXTS
        ]

        total = len(audio_paths)
        total_added = 0
        for i, p in enumerate(audio_paths):
            if on_progress:
                on_progress(i, total, Path(p).name)
            result = await self._add_one(p)
            total_added += result.get('n_added', 0)

        if on_progress:
            on_progress(total, total, "done")

        return {
            'n_files': total,
            'n_added': total_added,
            'n_total': self.n_vectors,
        }

    def _ingest_vectors(self, audio_file: str, features: list):
        """Add feature vectors to the live FAISS index."""
        if audio_file not in self.files:
            self.files.append(audio_file)
        fidx = self.files.index(audio_file)

        vecs, file_idx, starts, ends = [], [], [], []
        for feat in features:
            vec = np.asarray(
                feat['feature'], dtype=np.float32,
            ).flatten()
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            vecs.append(vec)
            file_idx.append(fidx)
            starts.append(feat['start'])
            ends.append(feat['end'])

        X = np.stack(vecs).astype(np.float32)

        if self.index is None:
            import faiss
            self.index = faiss.IndexFlatIP(X.shape[1])
        self.index.add(X)

        empty_i32 = np.array([], dtype=np.int32)
        empty_f32 = np.array([], dtype=np.float32)
        self.file_idx = np.concatenate([
            self.file_idx if self.file_idx is not None
            else empty_i32,
            np.array(file_idx, dtype=np.int32),
        ])
        self.start = np.concatenate([
            self.start if self.start is not None
            else empty_f32,
            np.array(starts, dtype=np.float32),
        ])
        self.end = np.concatenate([
            self.end if self.end is not None
            else empty_f32,
            np.array(ends, dtype=np.float32),
        ])
