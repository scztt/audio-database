"""Async AudioDatabase — FAISS index management and search."""

import asyncio
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import faiss
import numpy as np

from .config import DATA_DIR, compute_settings_hash, load_config
from .features.vggish import analyze_audio_file, feature_for_time
from .sidecar import (
    all_sidecars,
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
    """Async FAISS-backed audio similarity database."""

    def __init__(self, index_dir: str = 'data'):
        self.index_dir = Path(index_dir)
        self.index: Optional[faiss.Index] = None
        self.files: List[str] = []
        self.file_idx: Optional[np.ndarray] = None
        self.start: Optional[np.ndarray] = None
        self.end: Optional[np.ndarray] = None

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

        t0 = time.time()
        self.index = faiss.read_index(str(faiss_path))
        meta = np.load(str(self.index_dir / 'audio_meta.npz'))
        with open(str(self.index_dir / 'audio_files.json'), 'r') as f:
            self.files = json.load(f)
        self.file_idx = meta['file_idx']
        self.start = meta['start']
        self.end = meta['end']

        elapsed = time.time() - t0
        log.info("Loaded index: %d vectors, %d files in %.3fs",
                 self.n_vectors, self.n_files, elapsed)
        return True

    async def reload(self):
        """Reload index from disk."""
        await self.load()

    # --- Search ---

    async def search(self, query_vec: np.ndarray, top_k: int = 10,
                     skip_file: Optional[str] = None) -> List[Dict[str, Any]]:
        """Search index with a 128-dim vector. Returns list of result dicts."""
        if self.index is None:
            return []

        vec = query_vec.astype(np.float32)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        vec = vec.reshape(1, -1)

        search_k = top_k * 3 if skip_file else top_k
        scores, indices = self.index.search(
            vec, min(search_k, self.index.ntotal),
        )

        results = []
        for idx, score in zip(indices[0], scores[0]):
            if idx < 0:
                continue
            fpath = self.files[self.file_idx[idx]]
            if skip_file and fpath == skip_file:
                continue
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

    async def search_by_file(self, path: str, time_s: float,
                             top_k: int = 10,
                             skip_same: bool = True) -> List[Dict[str, Any]]:
        """Find similar sounds to a specific moment in a file."""
        sc = find_sidecar(Path(path))
        if sc is None:
            raise FileNotFoundError(f"No sidecar for: {path}")
        data = read_sidecar(sc)

        query_vec = feature_for_time(data['features'], time_s)
        if query_vec is None:
            raise ValueError(f"No feature at time {time_s}s in {path}")

        skip_file = data.get('audio_file', path) if skip_same else None
        return await self.search(query_vec, top_k, skip_file=skip_file)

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

    # --- Build ---

    async def build(self, root: str,
                    on_progress: ProgressCallback = None) -> Dict[str, Any]:
        """Build FAISS index from all sidecar files under root."""
        return await asyncio.to_thread(self._build_sync, root, on_progress)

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

        index = faiss.IndexFlatIP(dim)
        index.add(X)

        faiss.write_index(index, str(self.index_dir / 'audio.faiss'))
        np.savez(
            str(self.index_dir / 'audio_meta.npz'),
            file_idx=np.array(file_indices, dtype=np.int32),
            start=np.array(starts, dtype=np.float32),
            end=np.array(ends, dtype=np.float32),
        )
        with open(str(self.index_dir / 'audio_files.json'), 'w') as f:
            json.dump(unique_files, f)

        # Update live state
        self.index = index
        self.files = unique_files
        self.file_idx = np.array(file_indices, dtype=np.int32)
        self.start = np.array(starts, dtype=np.float32)
        self.end = np.array(ends, dtype=np.float32)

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
        log.info("Index built: %d vectors, %d files in %.1fs",
                 stats['n_vectors'], stats['n_files'], elapsed)
        return stats

    # --- Add to live index ---

    async def add_file(self, audio_path: str, settings: Dict[str, Any],
                       on_progress: ProgressCallback = None) -> Dict[str, Any]:
        """Analyze a single file and add its vectors to the live index."""
        return await asyncio.to_thread(
            self._add_file_sync, audio_path, settings, on_progress,
        )

    def _add_file_sync(self, audio_path: str, settings: Dict[str, Any],
                       on_progress: ProgressCallback = None) -> Dict[str, Any]:
        settings_hash = compute_settings_hash(settings)
        fpath = Path(audio_path)

        # Analyze if needed
        if should_analyze(fpath, settings_hash):
            if on_progress:
                on_progress(0, 1, f"analyzing {fpath.name}")
            features = analyze_audio_file(fpath, settings)
            sc = sidecar_path(fpath)
            from .config import compute_file_modtime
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

        # Add to file list
        if audio_file not in self.files:
            self.files.append(audio_file)
        fidx = self.files.index(audio_file)

        new_vecs = []
        new_file_idx = []
        new_starts = []
        new_ends = []
        for feat in features:
            vec = np.asarray(feat['feature'], dtype=np.float32).flatten()
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            new_vecs.append(vec)
            new_file_idx.append(fidx)
            new_starts.append(feat['start'])
            new_ends.append(feat['end'])

        X = np.stack(new_vecs).astype(np.float32)

        if self.index is None:
            self.index = faiss.IndexFlatIP(X.shape[1])
        self.index.add(X)

        self.file_idx = np.concatenate([
            self.file_idx if self.file_idx is not None else np.array([], dtype=np.int32),
            np.array(new_file_idx, dtype=np.int32),
        ])
        self.start = np.concatenate([
            self.start if self.start is not None else np.array([], dtype=np.float32),
            np.array(new_starts, dtype=np.float32),
        ])
        self.end = np.concatenate([
            self.end if self.end is not None else np.array([], dtype=np.float32),
            np.array(new_ends, dtype=np.float32),
        ])

        if on_progress:
            on_progress(1, 1, "done")

        return {
            'file': audio_file,
            'n_added': len(new_vecs),
            'n_total': self.n_vectors,
        }

    async def add_glob(self, pattern: str, settings: Dict[str, Any],
                       on_progress: ProgressCallback = None) -> Dict[str, Any]:
        """Resolve glob, analyze, and add all matching files."""
        import glob
        paths = sorted(glob.glob(pattern, recursive=True))
        audio_paths = [
            p for p in paths
            if Path(p).suffix.lower() in {'.wav', '.aiff', '.aif', '.flac', '.mp3'}
        ]

        total = len(audio_paths)
        total_added = 0
        for i, p in enumerate(audio_paths):
            if on_progress:
                on_progress(i, total, Path(p).name)
            result = await self.add_file(p, settings, on_progress=None)
            total_added += result.get('n_added', 0)

        if on_progress:
            on_progress(total, total, "done")

        return {
            'n_files': total,
            'n_added': total_added,
            'n_total': self.n_vectors,
        }
