"""AudioDatabase — multi-model FAISS index management, search, and interpolation.

This is the single backend that owns all business logic.
Frontends (OSC, CLI) should only parse input, call methods here, and format output.
"""

import asyncio
import gc
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .config import (
    BASE_HOP, MODEL_CONFIGS, TEMPORAL_MODES,
    TIME_SCALE_SECONDS, TIME_SCALES, model_settings_hash,
)
from .features import get_array_analyzer
from .sidecar import (
    all_sidecars, find_audio_files, find_sidecar,
    models_needing_analysis, read_sidecar, update_sidecar,
)

log = logging.getLogger(__name__)

# Type for progress callbacks: (current, total, message)
ProgressCallback = Optional[Callable[[int, int, str], None]]


# --- Data structures ---

@dataclass
class IndexData:
    """One FAISS index with its metadata."""
    index: Any = None          # faiss.Index (lazy import)
    files: List[str] = field(default_factory=list)
    file_idx: Optional[np.ndarray] = None
    start: Optional[np.ndarray] = None
    end: Optional[np.ndarray] = None
    dim: int = 128
    mel_mean: Optional[np.ndarray] = None      # for mel normalization
    pca_matrix: Optional[np.ndarray] = None    # for concat2 mode
    pca_mean: Optional[np.ndarray] = None      # PCA centering

    @property
    def n_vectors(self) -> int:
        return self.index.ntotal if self.index else 0

    @property
    def n_files(self) -> int:
        return len(self.files)


def _index_key(model: str, scale: str, mode: str) -> str:
    """Canonical name for an index: 'vggish_2s_average'."""
    return f"{model}_{scale}_{mode}"


class AudioDatabase:
    """Multi-model FAISS-backed audio similarity database.

    This is the single backend for all operations. Frontends (CLI, OSC)
    delegate here — they should contain no business logic of their own.
    """

    CACHE_DIR = '.audiodb'

    def __init__(self, sounds_root: str = '.'):
        self.sounds_root = Path(sounds_root)
        self.indexes: Dict[str, IndexData] = {}

    @property
    def cache_path(self) -> Path:
        return self.sounds_root / self.CACHE_DIR

    @property
    def stats(self) -> Dict[str, Any]:
        """Summary stats across all loaded indexes."""
        idx_stats = {}
        for key, idx in self.indexes.items():
            idx_stats[key] = {
                'n_vectors': idx.n_vectors,
                'n_files': idx.n_files,
                'dim': idx.dim,
            }
        return {
            'n_indexes': len(self.indexes),
            'sounds_root': str(self.sounds_root),
            'indexes': idx_stats,
        }

    # ================================================================
    # ANALYSIS — run feature extractors, write v2 sidecars
    # ================================================================

    async def analyze(
        self, folder: Optional[str] = None,
        models: Optional[List[str]] = None,
        on_progress: ProgressCallback = None,
    ) -> Dict[str, Any]:
        """Analyze all audio files in a folder with all requested models.

        Processes files sequentially. VGGish and Mel run in the thread pool
        for each file, but only one file at a time to avoid memory bloat.

        Progress callback receives (current_file_index, total_files, filename)
        and optionally can be called with keyword style if it accepts **kwargs.
        After completion, the return dict includes duration_s for total audio processed.
        """
        import os

        folder = folder or str(self.sounds_root)
        models = models or list(MODEL_CONFIGS.keys())
        model_hashes = {m: model_settings_hash(m) for m in models}

        paths = find_audio_files(folder)
        total = len(paths)
        analyzed = 0
        skipped = 0
        errors = 0
        duration_processed = 0.0  # cumulative audio seconds

        # Estimate total audio duration from file sizes (rough: ~2 bytes/sample at 16kHz)
        # This is fast since it only stats files, doesn't read them.
        sample_rate = MODEL_CONFIGS[models[0]]['sample_rate']
        total_size = 0
        for p in paths:
            try:
                total_size += os.path.getsize(p)
            except OSError:
                pass
        # Rough estimate: WAV is ~2 bytes/sample mono 16-bit @ sample_rate
        estimated_total_duration = total_size / (sample_rate * 2)

        for i, fpath in enumerate(paths):
            if on_progress:
                on_progress(i, total, fpath.name,
                            duration_processed=duration_processed,
                            estimated_total_duration=estimated_total_duration)

            needed = models_needing_analysis(fpath, model_hashes)
            if not needed:
                # Estimate duration for skipped files from file size
                try:
                    fsize = os.path.getsize(fpath)
                    duration_processed += fsize / (sample_rate * 2)
                except OSError:
                    pass
                skipped += 1
                continue

            try:
                file_duration = await asyncio.to_thread(
                    self._analyze_file_sync, fpath, needed,
                )
                duration_processed += file_duration
                analyzed += 1
            except Exception as e:
                log.error("Error analyzing %s: %s: %s", fpath, type(e).__name__, e)
                errors += 1

            # Periodic GC every 500 files
            if analyzed > 0 and analyzed % 500 == 0:
                gc.collect()

        gc.collect()

        if on_progress:
            on_progress(total, total, "done",
                        duration_processed=duration_processed,
                        estimated_total_duration=estimated_total_duration)

        return {
            'analyzed': analyzed,
            'total': total,
            'skipped': skipped,
            'errors': errors,
            'models': models,
            'duration_s': duration_processed,
        }

    def _analyze_file_sync(self, fpath: Path, models: List[str]) -> float:
        """Analyze a single file with the given models.

        Loads audio once, runs each model sequentially, writes sidecar.
        Runs in a thread via asyncio.to_thread from analyze().
        Returns audio duration in seconds.
        """
        import warnings

        import librosa

        # Load audio once (suppress audioread fallback warnings)
        sample_rate = MODEL_CONFIGS[models[0]]['sample_rate']
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            warnings.simplefilter("ignore", FutureWarning)
            y, sr = librosa.load(str(fpath), sr=sample_rate, mono=True)

        duration = len(y) / sr

        for model_name in models:
            config = MODEL_CONFIGS[model_name]
            analyzer = get_array_analyzer(model_name)
            extra = {k: v for k, v in config.items()
                     if k not in ('window', 'hop', 'sample_rate')}

            result = analyzer(
                y, sr,
                window=config['window'],
                hop=config['hop'],
                sample_rate=config['sample_rate'],
                **extra,
            )
            update_sidecar(fpath, model_name, result)
            del result

        del y
        return duration

    async def analyze_file(
        self, audio_path: str,
        models: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Analyze a single file (for on-the-fly queries)."""
        models = models or list(MODEL_CONFIGS.keys())
        model_hashes = {m: model_settings_hash(m) for m in models}
        fpath = Path(audio_path)

        needed = models_needing_analysis(fpath, model_hashes)
        if needed:
            await asyncio.to_thread(self._analyze_file_sync, fpath, needed)

        sc = find_sidecar(fpath)
        if sc is None:
            raise FileNotFoundError(f"Could not analyze: {audio_path}")
        return read_sidecar(sc)

    # ================================================================
    # LOAD — read cached FAISS indexes from disk
    # ================================================================

    async def load(
        self, models: Optional[List[str]] = None,
        scales: Optional[List[str]] = None,
        modes: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Load FAISS indexes from .audiodb/ cache."""
        return await asyncio.to_thread(
            self._load_sync, models, scales, modes,
        )

    def _load_sync(
        self,
        models: Optional[List[str]] = None,
        scales: Optional[List[str]] = None,
        modes: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        models = models or list(MODEL_CONFIGS.keys())
        scales = scales or TIME_SCALES
        modes = modes or TEMPORAL_MODES

        cache = self.cache_path
        if not cache.exists():
            log.warning("No cache directory at %s", cache)
            return {'loaded': 0}

        loaded = 0
        t0 = time.time()

        for model in models:
            for scale in scales:
                for mode in modes:
                    key = _index_key(model, scale, mode)
                    idx = self._load_one_index(cache, key)
                    if idx is not None:
                        self.indexes[key] = idx
                        loaded += 1

        elapsed = time.time() - t0
        total_vecs = sum(idx.n_vectors for idx in self.indexes.values())
        log.info(
            "Loaded %d indexes (%d total vectors) in %.3fs",
            loaded, total_vecs, elapsed,
        )
        return {'loaded': loaded, 'total_vectors': total_vecs}

    def _load_one_index(self, cache: Path, key: str) -> Optional[IndexData]:
        """Load a single index from cache."""
        faiss_path = cache / f'{key}.faiss'
        meta_path = cache / f'{key}.meta.npz'

        if not faiss_path.exists() or not meta_path.exists():
            return None

        import faiss

        index = faiss.read_index(str(faiss_path))
        meta = np.load(str(meta_path), allow_pickle=True)

        idx = IndexData(
            index=index,
            files=meta['files'].tolist(),
            file_idx=meta['file_idx'],
            start=meta['start'],
            end=meta['end'],
            dim=index.d,
        )

        # Load optional normalization data
        if 'mel_mean' in meta:
            idx.mel_mean = meta['mel_mean']
        if 'pca_matrix' in meta:
            idx.pca_matrix = meta['pca_matrix']
        if 'pca_mean' in meta:
            idx.pca_mean = meta['pca_mean']

        log.info(
            "  %s: %d vectors, %d files, %dd",
            key, idx.n_vectors, idx.n_files, idx.dim,
        )
        return idx

    # ================================================================
    # BUILD — construct multi-scale FAISS indexes from sidecars
    # ================================================================

    async def build(
        self, root: Optional[str] = None,
        models: Optional[List[str]] = None,
        scales: Optional[List[str]] = None,
        modes: Optional[List[str]] = None,
        on_progress: ProgressCallback = None,
    ) -> Dict[str, Any]:
        """Build FAISS indexes from all sidecar files under root."""
        return await asyncio.to_thread(
            self._build_sync, root, models, scales, modes, on_progress,
        )

    def _build_sync(
        self,
        root: Optional[str] = None,
        models: Optional[List[str]] = None,
        scales: Optional[List[str]] = None,
        modes: Optional[List[str]] = None,
        on_progress: ProgressCallback = None,
    ) -> Dict[str, Any]:
        t0 = time.time()
        root = root or str(self.sounds_root)
        models = models or list(MODEL_CONFIGS.keys())
        scales = scales or TIME_SCALES
        modes = modes or TEMPORAL_MODES

        cache = Path(root) / self.CACHE_DIR
        cache.mkdir(parents=True, exist_ok=True)

        # Phase 1: Read all sidecars, collect base vectors per model
        log.info("Reading sidecars from %s...", root)
        base_data = self._collect_base_vectors(root, models, on_progress)

        # Phase 2: Build indexes for each (model, scale, mode)
        built = 0
        configs = [
            (model, scale, mode)
            for model in models
            for scale in scales
            for mode in modes
        ]
        total_configs = len(configs)

        for ci, (model, scale, mode) in enumerate(configs):
            if on_progress:
                key = _index_key(model, scale, mode)
                on_progress(ci, total_configs, f"Building {key}")

            if model not in base_data:
                continue

            idx = self._build_one_index(
                base_data[model], model, scale, mode,
            )
            if idx is not None:
                key = _index_key(model, scale, mode)
                self.indexes[key] = idx
                self._save_one_index(cache, key, idx)
                built += 1

        if on_progress:
            on_progress(total_configs, total_configs, "done")

        elapsed = time.time() - t0
        total_vecs = sum(idx.n_vectors for idx in self.indexes.values())

        log.info(
            "Built %d indexes (%d total vectors) in %.1fs",
            built, total_vecs, elapsed,
        )
        return {
            'built': built,
            'total_vectors': total_vecs,
            'build_time': elapsed,
        }

    def _collect_base_vectors(
        self, root: str, models: List[str],
        on_progress: ProgressCallback = None,
    ) -> Dict[str, Dict[str, Any]]:
        """Read all sidecars and collect raw base vectors per model.

        Returns: {model_name: {vectors, file_idx, starts, ends, files}}
        """
        sidecars_list = all_sidecars(root)
        total = len(sidecars_list)
        log.info("Found %d sidecar files", total)

        # Per-model accumulators
        accum = {}
        for model in models:
            accum[model] = {
                'all_vecs': [],
                'file_indices': [],
                'starts': [],
                'ends': [],
                'files': [],
                'file_map': {},
            }

        for i, sc in enumerate(sidecars_list):
            if on_progress and i % 500 == 0:
                on_progress(i, total, f"Reading sidecars ({i}/{total})")

            try:
                data = read_sidecar(sc)
            except Exception:
                continue

            analyses = data.get('analyses', {})
            audio_file = data.get('file', str(sc))

            for model in models:
                if model not in analyses:
                    continue
                model_data = analyses[model]
                vectors = model_data.get('vectors', [])
                starts = model_data.get('starts', [])
                ends = model_data.get('ends', [])

                if not vectors:
                    continue

                a = accum[model]
                if audio_file not in a['file_map']:
                    a['file_map'][audio_file] = len(a['files'])
                    a['files'].append(audio_file)
                fidx = a['file_map'][audio_file]

                for vi in range(len(vectors)):
                    a['all_vecs'].append(
                        np.asarray(vectors[vi], dtype=np.float32),
                    )
                    a['file_indices'].append(fidx)
                    a['starts'].append(starts[vi])
                    a['ends'].append(ends[vi])

        # Pack into arrays
        result = {}
        for model in models:
            a = accum[model]
            if not a['all_vecs']:
                continue
            result[model] = {
                'vectors': np.stack(a['all_vecs']),
                'file_idx': np.array(a['file_indices'], dtype=np.int32),
                'starts': np.array(a['starts'], dtype=np.float32),
                'ends': np.array(a['ends'], dtype=np.float32),
                'files': a['files'],
            }
            log.info(
                "  %s: %d vectors from %d files",
                model, len(a['all_vecs']), len(a['files']),
            )
        return result

    def _build_one_index(
        self, base: Dict[str, Any],
        model: str, scale: str, mode: str,
    ) -> Optional[IndexData]:
        """Build a single FAISS index for one (model, scale, mode)."""
        import faiss

        scale_s = TIME_SCALE_SECONDS[scale]

        # Construct multi-scale vectors
        vecs, file_idx, starts, ends = _build_scale_vectors(
            base['vectors'], base['file_idx'],
            base['starts'], base['ends'],
            scale_s, mode, hop_s=BASE_HOP,
        )

        if len(vecs) == 0:
            return None

        # Drop rows with NaN/Inf (can occur from silent or corrupt audio)
        finite_mask = np.all(np.isfinite(vecs), axis=1)
        n_bad = int((~finite_mask).sum())
        if n_bad > 0:
            log.warning(
                "  %s_%s_%s: dropping %d non-finite vectors (of %d)",
                model, scale, mode, n_bad, len(vecs),
            )
            vecs = vecs[finite_mask]
            file_idx = file_idx[finite_mask]
            starts = starts[finite_mask]
            ends = ends[finite_mask]
        if len(vecs) == 0:
            return None

        # Compute normalization parameters (build-only: fit on training data)
        mel_mean = None
        if model == 'mel':
            mel_mean = vecs.mean(axis=0).astype(np.float32)

        pca_matrix = None
        pca_mean = None
        if mode == 'concat2':
            # PCA must be fit on mel-centered data (if mel)
            fit_vecs = vecs - mel_mean if mel_mean is not None else vecs
            _, pca_matrix, pca_mean = _apply_pca(fit_vecs, target_variance=0.95)

        # Apply normalization (shared with query path)
        vecs = _normalize_for_search(
            vecs, model, mode, mel_mean, pca_matrix, pca_mean,
        )

        # Build FAISS index
        dim = vecs.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(vecs)

        key = _index_key(model, scale, mode)
        log.info(
            "  %s: %d vectors, %dd",
            key, index.ntotal, dim,
        )

        return IndexData(
            index=index,
            files=base['files'],
            file_idx=file_idx,
            start=starts,
            end=ends,
            dim=dim,
            mel_mean=mel_mean,
            pca_matrix=pca_matrix,
            pca_mean=pca_mean,
        )

    def _save_one_index(self, cache: Path, key: str, idx: IndexData):
        """Write a single index + metadata to cache."""
        import faiss
        faiss.write_index(idx.index, str(cache / f'{key}.faiss'))

        save_dict = {
            'files': np.array(idx.files, dtype=object),
            'file_idx': idx.file_idx,
            'start': idx.start,
            'end': idx.end,
        }
        if idx.mel_mean is not None:
            save_dict['mel_mean'] = idx.mel_mean
        if idx.pca_matrix is not None:
            save_dict['pca_matrix'] = idx.pca_matrix
        if idx.pca_mean is not None:
            save_dict['pca_mean'] = idx.pca_mean

        np.savez(str(cache / f'{key}.meta.npz'), **save_dict)

    # ================================================================
    # SEARCH — single-model, fused, by-file
    # ================================================================

    async def search(
        self,
        query_file: str,
        query_time: float = 0.0,
        model: str = 'vggish',
        scale: str = '2s',
        mode: str = 'average',
        max_results: int = 20,
        min_similarity: Optional[float] = None,
        exclude_file: bool = True,
        unique_files: bool = True,
    ) -> List[Dict[str, Any]]:
        """Search a single index for similar sounds.

        On-the-fly analysis if the query file has no sidecar.
        """
        key = _index_key(model, scale, mode)
        idx = self.indexes.get(key)
        if idx is None:
            raise ValueError(f"Index '{key}' not loaded")

        # Build query vector using same code path as index build
        query_vec = await self._get_search_vector(
            query_file, query_time, model, scale, mode,
        )

        return self._search_index(
            idx, query_vec, max_results, min_similarity,
            exclude_file=query_file if exclude_file else None,
            unique_files=unique_files,
        )

    async def search_fused(
        self,
        query_file: str,
        query_time: float = 0.0,
        models: Optional[List[str]] = None,
        weights: Optional[List[float]] = None,
        scale: str = '2s',
        mode: str = 'average',
        pool_k: int = 75,
        max_results: int = 20,
    ) -> List[Dict[str, Any]]:
        """Score-fusion search across multiple models.

        Searches each model's index independently, normalizes scores,
        unions pools with weighted fusion.
        """
        models = models or ['vggish', 'mel']
        weights = weights or [0.5] * len(models)

        # Get fully-normalized query vectors for each model
        query_vecs = {}
        for model in models:
            query_vecs[model] = await self._get_search_vector(
                query_file, query_time, model, scale, mode,
            )

        return await asyncio.to_thread(
            self._search_fused_sync,
            query_vecs, models, weights, scale, mode,
            pool_k, max_results,
            exclude_file=query_file,
        )

    def _search_fused_sync(
        self,
        query_vecs: Dict[str, np.ndarray],
        models: List[str],
        weights: List[float],
        scale: str,
        mode: str,
        pool_k: int,
        max_results: int,
        exclude_file: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Sync implementation of fused search."""
        # Search each model independently
        pools = {}
        for model, weight in zip(models, weights):
            key = _index_key(model, scale, mode)
            idx = self.indexes.get(key)
            if idx is None:
                continue

            # Vectors are already normalized by _get_search_vector
            query_vec = query_vecs[model].reshape(1, -1)

            search_k = min(500, idx.n_vectors)
            scores, indices = idx.index.search(query_vec, search_k)

            # Build candidate dict {vec_idx: (score, file, start, end)}
            candidates = {}
            for vi, score in zip(indices[0], scores[0]):
                if vi < 0:
                    continue
                fpath = idx.files[idx.file_idx[vi]]
                if exclude_file and fpath == exclude_file:
                    continue
                candidates[int(vi)] = {
                    'score': float(score),
                    'file': fpath,
                    'start': float(idx.start[vi]),
                    'end': float(idx.end[vi]),
                }

            if not candidates:
                continue

            # Form adaptive-K pool
            all_scores = sorted(
                [c['score'] for c in candidates.values()], reverse=True,
            )
            if len(all_scores) >= pool_k:
                margin = all_scores[0] - all_scores[pool_k - 1]
            else:
                margin = all_scores[0] - all_scores[-1] if len(all_scores) > 1 else 0.01

            best_score = all_scores[0]
            pool = {
                vi: c for vi, c in candidates.items()
                if c['score'] >= best_score - margin
            }

            # Normalize scores within pool to [0, 1]
            pool_scores = [c['score'] for c in pool.values()]
            s_max, s_min = max(pool_scores), min(pool_scores)
            spread = s_max - s_min
            if spread < 1e-8:
                for c in pool.values():
                    c['norm_score'] = 1.0
            else:
                for c in pool.values():
                    c['norm_score'] = (c['score'] - s_min) / spread

            pools[model] = (pool, weight)

        if not pools:
            return []

        # Union pools with weighted fusion
        # Use file+start as the join key (since indexes share time alignment)
        fused = {}
        for model, (pool, weight) in pools.items():
            for vi, c in pool.items():
                join_key = (c['file'], c['start'])
                if join_key not in fused:
                    fused[join_key] = {
                        'file': c['file'],
                        'start': c['start'],
                        'end': c['end'],
                        'fused_score': 0.0,
                    }
                fused[join_key]['fused_score'] += weight * c['norm_score']

        # Sort by fused score, return top results
        results = sorted(
            fused.values(), key=lambda x: x['fused_score'], reverse=True,
        )

        # Deduplicate by file if desired
        seen_files = set()
        final = []
        for r in results:
            if r['file'] in seen_files:
                continue
            seen_files.add(r['file'])
            final.append({
                'file': r['file'],
                'start': r['start'],
                'end': r['end'],
                'score': r['fused_score'],
            })
            if len(final) >= max_results:
                break
        return final

    # ================================================================
    # INTERPOLATION — slerp with dual error-diffusion
    # ================================================================

    async def interpolate(
        self,
        source_a: Tuple[str, float],
        source_b: Tuple[str, float],
        n_steps: int = 20,
        models: Optional[List[str]] = None,
        weights: Optional[List[float]] = None,
        pool_k: int = 75,
        scale: str = '2s',
        mode: str = 'average',
        seed: Optional[int] = None,
        no_repeats: bool = True,
    ) -> List[Dict[str, Any]]:
        """Interpolate between two sounds using score fusion.

        source_a/b: (file_path, time_seconds)
        no_repeats: exclude previously picked segments from the pool.
        Returns list of {file, start, end, score, step, t}.
        """
        models = models or ['vggish', 'mel']
        weights = weights or [0.5] * len(models)

        # Get fully-normalized source vectors for each model
        vecs_a, vecs_b = {}, {}
        for model in models:
            vecs_a[model] = await self._get_search_vector(
                source_a[0], source_a[1], model, scale, mode,
            )
            vecs_b[model] = await self._get_search_vector(
                source_b[0], source_b[1], model, scale, mode,
            )

        return await asyncio.to_thread(
            self._interpolate_sync,
            vecs_a, vecs_b, n_steps, models, weights,
            pool_k, scale, mode,
            exclude_files={source_a[0], source_b[0]} if no_repeats else set(),
            seed=seed,
            no_repeats=no_repeats,
        )

    def _interpolate_sync(
        self,
        vecs_a: Dict[str, np.ndarray],
        vecs_b: Dict[str, np.ndarray],
        n_steps: int,
        models: List[str],
        weights: List[float],
        pool_k: int,
        scale: str,
        mode: str,
        exclude_files: set,
        seed: Optional[int] = None,
        no_repeats: bool = True,
    ) -> List[Dict[str, Any]]:
        """Sync implementation of interpolation.

        Uses weighted stochastic pick from the adaptive-K pool and
        Floyd-Steinberg error diffusion: after each pick, the error
        between ideal slerp vector and actual matched vector is
        accumulated and added to the next step's query. This naturally
        prevents repeats by pushing queries away from recently-picked
        regions.
        """
        rng = np.random.default_rng(seed)

        # Vectors are already normalized by _get_search_vector
        norm_a = {m: v for m, v in vecs_a.items()}
        norm_b = {m: v for m, v in vecs_b.items()}

        # Calibrate single margin per model (applied via half-sine envelope)
        margins = {}
        for model in models:
            key = _index_key(model, scale, mode)
            idx = self.indexes.get(key)
            if idx is None:
                continue
            margins[model] = _calibrate_margin(
                idx, norm_a[model], norm_b[model],
                pool_k, exclude_files,
            )

        # Floyd-Steinberg error accumulators per model
        errors = {}
        for model in models:
            key = _index_key(model, scale, mode)
            idx = self.indexes.get(key)
            dim = idx.dim if idx else 128
            errors[model] = np.zeros(dim, dtype=np.float32)

        path = []
        used_segments = set() if no_repeats else None
        steps_t = [i / n_steps for i in range(n_steps + 1)]

        for si, t in enumerate(steps_t):
            # Slerp + error correction for each model
            query_vecs = {}
            ideal_vecs = {}
            for model in models:
                if model not in norm_a or model not in norm_b:
                    continue
                ideal = _slerp(norm_a[model], norm_b[model], t)
                ideal_vecs[model] = ideal
                query_vecs[model] = ideal + errors[model]

            # Fused search with weighted stochastic pick
            result = self._search_fused_step(
                query_vecs, models, weights, scale, mode,
                pool_k, exclude_files, margins, t, rng,
                used_segments,
            )

            if result is None:
                continue

            if used_segments is not None:
                used_segments.add((result['file'], result['start']))
            result['step'] = si
            result['t'] = t

            # Floyd-Steinberg error diffusion: reconstruct matched
            # vectors and accumulate difference from ideal.
            # Damp to 7/16 (F-S forward-neighbor coefficient) to
            # prevent ping-pong oscillation from 100% error transfer.
            model_vis = result.pop('_model_vis', {})
            for model in models:
                vi = model_vis.get(model)
                if vi is None:
                    continue
                key = _index_key(model, scale, mode)
                idx = self.indexes.get(key)
                if idx is None:
                    continue
                matched = idx.index.reconstruct(int(vi))
                errors[model] = (7.0 / 16.0) * (ideal_vecs[model] - matched)

            path.append(result)

        return path

    def _search_fused_step(
        self,
        query_vecs: Dict[str, np.ndarray],
        models: List[str],
        weights: List[float],
        scale: str,
        mode: str,
        pool_k: int,
        exclude_files: set,
        margins: Dict[str, float],
        t: float,
        rng: np.random.Generator,
        used_segments: Optional[set] = None,
    ) -> Optional[Dict[str, Any]]:
        """Single fused search step for interpolation.

        Searches each model, forms adaptive-K pools with half-sine
        margin envelope. Previously used segments (in used_segments)
        are excluded from the pool to prevent repeats.

        Picks from the pool using score-weighted softmax (stochastic).
        Returns per-model vector indices in '_model_vis' for Floyd-
        Steinberg error diffusion by the caller.
        """

        # Fetch candidates from each model (one FAISS query each)
        candidates_by_model = {}
        best_by_model = {}

        for model, weight in zip(models, weights):
            key = _index_key(model, scale, mode)
            idx = self.indexes.get(key)
            if idx is None or model not in query_vecs:
                continue

            query = query_vecs[model].copy().astype(np.float32)
            norm = np.linalg.norm(query)
            if norm > 0:
                query = query / norm
            query = query.reshape(1, -1)

            search_k = min(500, idx.n_vectors)
            scores, indices = idx.index.search(query, search_k)

            # Filter candidates — track vector index per model
            candidates = {}
            for vi, score in zip(indices[0], scores[0]):
                if vi < 0:
                    continue
                fpath = idx.files[idx.file_idx[vi]]
                if fpath in exclude_files:
                    continue
                candidates[int(vi)] = {
                    'score': float(score),
                    'file': fpath,
                    'start': float(idx.start[vi]),
                    'end': float(idx.end[vi]),
                    'vi': int(vi),
                }

            if not candidates:
                continue

            all_scores = sorted(
                [c['score'] for c in candidates.values()], reverse=True,
            )
            best_by_model[model] = all_scores[0]
            candidates_by_model[model] = (candidates, weight)

        if not candidates_by_model:
            return None

        # Try with increasing margin multipliers until we find unused segments
        base_margin_t = {
            model: _margin_envelope(margins.get(model, 0.0), t)
            for model in candidates_by_model
        }

        for margin_mult in (1.0, 2.0, 4.0, 1e6):
            pools_by_model = {}
            for model, (candidates, weight) in candidates_by_model.items():
                margin = base_margin_t[model] * margin_mult
                best = best_by_model[model]
                pool = {
                    vi: c for vi, c in candidates.items()
                    if c['score'] >= best - margin
                }

                if not pool:
                    continue

                # Normalize to [0, 1] for fusion weighting
                pool_scores = [c['score'] for c in pool.values()]
                s_max, s_min = max(pool_scores), min(pool_scores)
                spread = s_max - s_min
                if spread < 1e-8:
                    for c in pool.values():
                        c['norm_score'] = 1.0
                else:
                    for c in pool.values():
                        c['norm_score'] = (c['score'] - s_min) / spread

                pools_by_model[model] = (pool, weight)

            if not pools_by_model:
                continue

            # Union and fuse — track both fused score and per-model vis
            fused = {}
            for model, (pool, weight) in pools_by_model.items():
                for vi, c in pool.items():
                    join_key = (c['file'], c['start'])
                    if join_key not in fused:
                        fused[join_key] = {
                            'file': c['file'],
                            'start': c['start'],
                            'end': c['end'],
                            'fused_score': 0.0,
                            'raw_score': 0.0,
                            'model_vis': {},
                        }
                    fused[join_key]['fused_score'] += weight * c['norm_score']
                    fused[join_key]['raw_score'] += weight * c['score']
                    fused[join_key]['model_vis'][model] = c['vi']

            # Remove already-used segments
            if used_segments:
                fused = {k: v for k, v in fused.items() if k not in used_segments}

            if fused:
                break  # found unused candidates

        if not fused:
            return None

        # Weighted stochastic pick using softmax on fused scores
        items = list(fused.values())
        scores_arr = np.array([it['fused_score'] for it in items])

        if len(items) == 1:
            choice = 0
        else:
            # Temperature = score spread / 3 gives ~5% chance to worst item
            temp = max((scores_arr.max() - scores_arr.min()) / 3.0, 1e-8)
            logits = (scores_arr - scores_arr.max()) / temp
            probs = np.exp(logits)
            probs /= probs.sum()
            choice = int(rng.choice(len(items), p=probs))

        pick = items[choice]

        # Pool diagnostics
        raw_scores = np.array([it['raw_score'] for it in items])

        return {
            'file': pick['file'],
            'start': pick['start'],
            'end': pick['end'],
            'score': pick['raw_score'],
            'pool_size': len(items),
            'pool_score_min': float(raw_scores.min()),
            'pool_score_max': float(raw_scores.max()),
            '_model_vis': pick['model_vis'],
        }

    # ================================================================
    # HELPERS
    # ================================================================

    async def _get_base_vectors(
        self, file_path: str, model: str,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Get all raw base vectors for a file from sidecar (or analyze).

        Returns (vectors, starts, ends) — all as numpy arrays.
        """
        sc = find_sidecar(Path(file_path))
        if sc is None:
            await self.analyze_file(file_path, models=[model])
            sc = find_sidecar(Path(file_path))
            if sc is None:
                raise FileNotFoundError(f"Could not analyze: {file_path}")

        data = read_sidecar(sc)
        analyses = data.get('analyses', {})

        if model not in analyses:
            await self.analyze_file(file_path, models=[model])
            data = read_sidecar(find_sidecar(Path(file_path)))
            analyses = data.get('analyses', {})

        if model not in analyses:
            raise ValueError(f"No {model} analysis for {file_path}")

        model_data = analyses[model]
        vecs = np.asarray(model_data['vectors'], dtype=np.float32)
        starts = np.asarray(model_data['starts'], dtype=np.float32)
        ends = np.asarray(model_data['ends'], dtype=np.float32)
        return vecs, starts, ends

    async def _get_search_vector(
        self, file_path: str, time_s: float,
        model: str, scale: str, mode: str,
    ) -> np.ndarray:
        """Build a search vector using the same code path as index build.

        1. Get all base vectors from sidecar
        2. Find the window of base vectors around query_time (matching scale)
        3. Apply mode (average or concat2)
        4. Apply normalization (mel mean, PCA, L2)
        """
        key = _index_key(model, scale, mode)
        idx = self.indexes.get(key)
        if idx is None:
            raise ValueError(f"Index '{key}' not loaded")

        base_vecs, starts, ends = await self._get_base_vectors(file_path, model)

        # Build the scale/mode vector using the same function as build
        scale_s = TIME_SCALE_SECONDS[scale]
        # Make fake single-file arrays for _build_scale_vectors
        file_idx = np.zeros(len(base_vecs), dtype=np.int32)
        sv, _, sv_starts, sv_ends = _build_scale_vectors(
            base_vecs, file_idx, starts, ends, scale_s, mode, hop_s=BASE_HOP,
        )

        if len(sv) == 0:
            raise ValueError(f"No vectors for {file_path} at scale {scale}")

        # Find the scale vector closest to query_time
        best_i = 0
        best_dist = float('inf')
        for i in range(len(sv)):
            s, e = float(sv_starts[i]), float(sv_ends[i])
            if s <= time_s < e:
                best_i = i
                break
            center = (s + e) / 2
            dist = abs(center - time_s)
            if dist < best_dist:
                best_dist = dist
                best_i = i

        vec = sv[best_i].copy()

        # Apply the same normalization chain as build (shared function)
        return _normalize_for_search(
            vec, model, mode,
            mel_mean=idx.mel_mean,
            pca_matrix=idx.pca_matrix,
            pca_mean=idx.pca_mean,
        )

    def _search_index(
        self, idx: IndexData, query_vec: np.ndarray,
        max_results: int, min_similarity: Optional[float],
        exclude_file: Optional[str] = None,
        unique_files: bool = True,
    ) -> List[Dict[str, Any]]:
        """Search a single FAISS index."""
        query_vec = query_vec.reshape(1, -1)

        search_k = max_results * 100 if (exclude_file or unique_files) else max_results
        search_k = min(search_k, idx.n_vectors)

        scores, indices = idx.index.search(query_vec, search_k)

        results = []
        seen_files = set()
        for vi, score in zip(indices[0], scores[0]):
            if vi < 0:
                continue
            score = float(score)
            if min_similarity is not None and score < min_similarity:
                continue
            fpath = idx.files[idx.file_idx[vi]]
            if exclude_file and fpath == exclude_file:
                continue
            if unique_files and fpath in seen_files:
                continue
            seen_files.add(fpath)
            results.append({
                'file': fpath,
                'start': float(idx.start[vi]),
                'end': float(idx.end[vi]),
                'score': score,
            })
            if len(results) >= max_results:
                break
        return results

    async def random(self, count: int = 10,
                     model: str = 'vggish', scale: str = '2s',
                     mode: str = 'average') -> List[Dict[str, Any]]:
        """Return random entries from an index."""
        key = _index_key(model, scale, mode)
        idx = self.indexes.get(key)
        if idx is None or idx.n_vectors == 0:
            return []
        ids = np.random.randint(0, idx.n_vectors, size=count)
        return [
            {
                'file': idx.files[idx.file_idx[i]],
                'start': float(idx.start[i]),
                'end': float(idx.end[i]),
                'score': 0.0,
            }
            for i in ids
        ]

    async def reload(self):
        """Reload all indexes from cache."""
        await self.load()


# ================================================================
# MODULE-LEVEL UTILITIES (pure functions)
# ================================================================

def _build_scale_vectors(
    base_vecs: np.ndarray,
    file_idx: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    scale_s: float,
    mode: str,
    hop_s: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct multi-scale vectors from base 128d vectors.

    Slides a window of scale_s across each file's base vectors.
    mode='average': mean all chunks -> 128d
    mode='concat2': split into 2 halves, mean each, concat -> 256d

    Returns (vectors, file_idx, starts, ends).
    """
    chunks_per_window = max(1, int(round(scale_s / hop_s)))
    dim = base_vecs.shape[1]

    out_vecs, out_fi, out_starts, out_ends = [], [], [], []

    # Process per-file spans
    unique_files = np.unique(file_idx)
    for fi in unique_files:
        mask = file_idx == fi
        indices = np.where(mask)[0]

        if len(indices) < chunks_per_window:
            # File too short for this scale — use all chunks
            if mode == 'average':
                vec = base_vecs[indices].mean(axis=0)
                out_vecs.append(vec)
            elif mode == 'concat2':
                if len(indices) < 2:
                    # Single vector: duplicate for both halves
                    vec = base_vecs[indices[0]]
                    out_vecs.append(np.concatenate([vec, vec]))
                else:
                    half = len(indices) // 2
                    first_half = base_vecs[indices[:half]].mean(axis=0)
                    second_half = base_vecs[indices[half:]].mean(axis=0)
                    out_vecs.append(np.concatenate([first_half, second_half]))
            out_fi.append(fi)
            out_starts.append(starts[indices[0]])
            out_ends.append(ends[indices[-1]])
            continue

        # Slide window across file's vectors
        for wi in range(len(indices) - chunks_per_window + 1):
            window_indices = indices[wi:wi + chunks_per_window]
            window_vecs = base_vecs[window_indices]

            if mode == 'average':
                vec = window_vecs.mean(axis=0)
                out_vecs.append(vec)
            elif mode == 'concat2':
                half = chunks_per_window // 2
                first_half = window_vecs[:half].mean(axis=0)
                second_half = window_vecs[half:].mean(axis=0)
                out_vecs.append(np.concatenate([first_half, second_half]))

            out_fi.append(fi)
            out_starts.append(starts[window_indices[0]])
            out_ends.append(ends[window_indices[-1]])

    if not out_vecs:
        return (
            np.empty((0, dim), dtype=np.float32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.float32),
        )

    return (
        np.stack(out_vecs).astype(np.float32),
        np.array(out_fi, dtype=np.int32),
        np.array(out_starts, dtype=np.float32),
        np.array(out_ends, dtype=np.float32),
    )


def _normalize_for_search(
    vecs: np.ndarray,
    model: str,
    mode: str,
    mel_mean: Optional[np.ndarray] = None,
    pca_matrix: Optional[np.ndarray] = None,
    pca_mean: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Apply the normalization chain: mel mean-center → PCA project → L2 norm.

    Works for both single vectors (1d) and batches (2d).
    This is the SINGLE source of truth for the transform applied at build
    time and at query time — both must call this function.
    """
    is_single = vecs.ndim == 1
    if is_single:
        vecs = vecs[np.newaxis, :]

    # 1. Mel mean-centering
    if model == 'mel' and mel_mean is not None:
        vecs = vecs - mel_mean

    # 2. PCA projection (transform only — fitting is done separately at build)
    if mode == 'concat2' and pca_matrix is not None:
        if pca_mean is not None:
            vecs = vecs - pca_mean
        vecs = vecs @ pca_matrix.T

    # 3. L2 normalize
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    vecs = (vecs / norms).astype(np.float32)

    return vecs[0] if is_single else vecs


def _apply_pca(
    vecs: np.ndarray,
    target_variance: float = 0.95,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply PCA to reduce dimensionality, retaining target_variance.

    Returns (projected_vecs, pca_matrix, pca_mean).
    """
    from sklearn.decomposition import PCA

    # Find n_components for target variance
    pca_full = PCA(n_components=min(vecs.shape[1], vecs.shape[0]))
    pca_full.fit(vecs)

    cumvar = np.cumsum(pca_full.explained_variance_ratio_)
    n_components = int(np.searchsorted(cumvar, target_variance) + 1)
    n_components = max(n_components, 16)  # minimum 16d
    n_components = min(n_components, vecs.shape[1])

    pca = PCA(n_components=n_components)
    projected = pca.fit_transform(vecs).astype(np.float32)

    log.info(
        "  PCA: %dd -> %dd (%.1f%% variance)",
        vecs.shape[1], n_components,
        cumvar[n_components - 1] * 100,
    )

    return projected, pca.components_.astype(np.float32), pca.mean_.astype(np.float32)


def _slerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """Spherical linear interpolation between unit vectors."""
    dot = np.clip(float(np.dot(a, b)), -1.0, 1.0)
    omega = np.arccos(dot)
    if omega < 1e-6:
        v = (1 - t) * a + t * b
    else:
        so = np.sin(omega)
        v = np.sin((1 - t) * omega) / so * a + np.sin(t * omega) / so * b
    norm = np.linalg.norm(v)
    return (v / norm).astype(np.float32) if norm > 0 else v.astype(np.float32)


def _calibrate_margin(
    idx: IndexData,
    vec_a: np.ndarray,
    vec_b: np.ndarray,
    target_k: int,
    exclude_files: set,
) -> float:
    """Calibrate adaptive-K margin: single value from probes at t=0.25, 0.5, 0.75.

    Returns the mean score-range needed to capture target_k candidates,
    averaged across the three probe points. Applied via half-sine envelope
    by _margin_envelope().
    """
    sample_margins = []

    for t in [0.25, 0.5, 0.75]:
        query = _slerp(vec_a, vec_b, t).reshape(1, -1)

        search_k = min(500, idx.n_vectors)
        scores, indices = idx.index.search(query, search_k)

        filtered = []
        for vi, score in zip(indices[0], scores[0]):
            if vi < 0:
                continue
            fpath = idx.files[idx.file_idx[vi]]
            if fpath in exclude_files:
                continue
            filtered.append(float(score))

        if not filtered:
            sample_margins.append(0.0)
        elif len(filtered) < target_k:
            sample_margins.append(max(filtered[0] - filtered[-1], 0.0))
        else:
            sample_margins.append(max(filtered[0] - filtered[target_k - 1], 0.0))

    return sum(sample_margins) / len(sample_margins) if sample_margins else 0.0


def _margin_envelope(margin: float, t: float) -> float:
    """Half-sine envelope: margin * sin(π * t).

    Gives 0 at t=0 and t=1 (exact endpoint matches), full margin at
    t=0.5, and fast ramp-up from the endpoints (~31% at t=0.1).
    """
    return margin * np.sin(np.pi * t)
