"""Unit tests for core AudioDB functions.

Tests pure functions that don't require audio files or GPU:
- _build_scale_vectors
- _normalize_for_search
- _slerp
- _apply_pca
- sidecar read/write/version handling
- config hashes
"""

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

from audiodb.config import MODEL_CONFIGS, model_settings_hash
from audiodb.database import (
    _build_scale_vectors,
    _normalize_for_search,
    _slerp,
)
from audiodb.sidecar import (
    SIDECAR_VERSION,
    read_sidecar,
    should_analyze,
    update_sidecar,
    write_sidecar,
)


# ================================================================
# _build_scale_vectors
# ================================================================

class TestBuildScaleVectors:
    """Test multi-scale vector construction from base vectors."""

    def _make_base(self, n_files=2, vecs_per_file=6, dim=128):
        """Create synthetic base vectors for testing."""
        rng = np.random.default_rng(42)
        total = n_files * vecs_per_file
        vecs = rng.standard_normal((total, dim)).astype(np.float32)
        file_idx = np.repeat(np.arange(n_files), vecs_per_file).astype(np.int32)
        starts = np.tile(np.arange(vecs_per_file) * 0.5, n_files).astype(np.float32)
        ends = starts + 1.0  # 1s window, 0.5s hop
        return vecs, file_idx, starts, ends

    def test_average_1s_shape(self):
        """1s scale with average mode: each base vector becomes one output."""
        vecs, fi, starts, ends = self._make_base(n_files=1, vecs_per_file=4)
        out_v, out_fi, out_s, out_e = _build_scale_vectors(
            vecs, fi, starts, ends, scale_s=1.0, mode='average', hop_s=0.5,
        )
        # 1s / 0.5s = 2 chunks per window, 4 vecs -> 3 sliding windows
        assert out_v.shape == (3, 128)
        assert len(out_fi) == 3
        assert len(out_s) == 3

    def test_average_2s_shape(self):
        """2s scale with average: 4 chunks per window."""
        vecs, fi, starts, ends = self._make_base(n_files=1, vecs_per_file=6)
        out_v, out_fi, out_s, out_e = _build_scale_vectors(
            vecs, fi, starts, ends, scale_s=2.0, mode='average', hop_s=0.5,
        )
        # 2s / 0.5s = 4 chunks per window, 6 vecs -> 3 sliding windows
        assert out_v.shape == (3, 128)

    def test_concat2_doubles_dim(self):
        """concat2 mode produces 256d vectors (2 x 128d halves)."""
        vecs, fi, starts, ends = self._make_base(n_files=1, vecs_per_file=6)
        out_v, _, _, _ = _build_scale_vectors(
            vecs, fi, starts, ends, scale_s=2.0, mode='concat2', hop_s=0.5,
        )
        assert out_v.shape[1] == 256

    def test_multi_file_separation(self):
        """Vectors from different files don't mix in windows."""
        vecs, fi, starts, ends = self._make_base(n_files=3, vecs_per_file=4)
        out_v, out_fi, _, _ = _build_scale_vectors(
            vecs, fi, starts, ends, scale_s=1.0, mode='average', hop_s=0.5,
        )
        # Each file has 4 vecs, 2 chunks/window -> 3 windows per file
        assert len(np.unique(out_fi)) == 3
        for file_id in [0, 1, 2]:
            assert np.sum(out_fi == file_id) == 3

    def test_short_file_fallback(self):
        """File shorter than scale window still produces one vector."""
        vecs = np.random.randn(1, 128).astype(np.float32)
        fi = np.array([0], dtype=np.int32)
        starts = np.array([0.0], dtype=np.float32)
        ends = np.array([1.0], dtype=np.float32)

        out_v, _, _, _ = _build_scale_vectors(
            vecs, fi, starts, ends, scale_s=6.0, mode='average', hop_s=0.5,
        )
        assert out_v.shape == (1, 128)

    def test_short_file_concat2_single_vec(self):
        """Single vector file with concat2: duplicates for both halves."""
        vecs = np.ones((1, 128), dtype=np.float32)
        fi = np.array([0], dtype=np.int32)
        starts = np.array([0.0], dtype=np.float32)
        ends = np.array([1.0], dtype=np.float32)

        out_v, _, _, _ = _build_scale_vectors(
            vecs, fi, starts, ends, scale_s=6.0, mode='concat2', hop_s=0.5,
        )
        assert out_v.shape == (1, 256)
        # Both halves should be identical
        np.testing.assert_array_equal(out_v[0, :128], out_v[0, 128:])

    def test_empty_input(self):
        """Empty input returns empty arrays with correct shapes."""
        vecs = np.empty((0, 128), dtype=np.float32)
        fi = np.empty(0, dtype=np.int32)
        starts = np.empty(0, dtype=np.float32)
        ends = np.empty(0, dtype=np.float32)

        out_v, out_fi, out_s, out_e = _build_scale_vectors(
            vecs, fi, starts, ends, scale_s=2.0, mode='average', hop_s=0.5,
        )
        assert out_v.shape == (0, 128)
        assert len(out_fi) == 0

    def test_average_is_mean_of_window(self):
        """Average mode actually computes the mean of window vectors."""
        vecs = np.array([
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
        ], dtype=np.float32)
        fi = np.array([0, 0, 0], dtype=np.int32)
        starts = np.array([0.0, 0.5, 1.0], dtype=np.float32)
        ends = np.array([1.0, 1.5, 2.0], dtype=np.float32)

        out_v, _, _, _ = _build_scale_vectors(
            vecs, fi, starts, ends, scale_s=1.0, mode='average', hop_s=0.5,
        )
        # Window of 2: [0,1] -> mean([1,0],[0,1])=[0.5,0.5]
        np.testing.assert_allclose(out_v[0], [0.5, 0.5])
        # Window [1,2] -> mean([0,1],[1,1])=[0.5,1.0]
        np.testing.assert_allclose(out_v[1], [0.5, 1.0])


# ================================================================
# _normalize_for_search
# ================================================================

class TestNormalizeForSearch:
    """Test the shared normalization pipeline."""

    def test_l2_normalize_vggish(self):
        """VGGish average: just L2 normalize."""
        vecs = np.array([[3.0, 4.0]], dtype=np.float32)
        out = _normalize_for_search(vecs, 'vggish', 'average')
        np.testing.assert_allclose(out[0], [0.6, 0.8], atol=1e-6)

    def test_l2_unit_norm(self):
        """Output vectors should have unit L2 norm."""
        rng = np.random.default_rng(42)
        vecs = rng.standard_normal((10, 128)).astype(np.float32)
        out = _normalize_for_search(vecs, 'vggish', 'average')
        norms = np.linalg.norm(out, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-6)

    def test_mel_mean_centering(self):
        """Mel model subtracts mel_mean before normalizing."""
        vecs = np.array([[5.0, 5.0]], dtype=np.float32)
        mel_mean = np.array([3.0, 1.0], dtype=np.float32)
        out = _normalize_for_search(vecs, 'mel', 'average', mel_mean=mel_mean)
        # After centering: [2.0, 4.0], norm = sqrt(20), normalized
        expected = np.array([2.0, 4.0]) / np.sqrt(20)
        np.testing.assert_allclose(out[0], expected, atol=1e-6)

    def test_vggish_ignores_mel_mean(self):
        """VGGish model ignores mel_mean even if provided."""
        vecs = np.array([[3.0, 4.0]], dtype=np.float32)
        mel_mean = np.array([100.0, 100.0], dtype=np.float32)
        out = _normalize_for_search(vecs, 'vggish', 'average', mel_mean=mel_mean)
        np.testing.assert_allclose(out[0], [0.6, 0.8], atol=1e-6)

    def test_pca_projection_concat2(self):
        """concat2 mode applies PCA projection and reduces dimension."""
        rng = np.random.default_rng(42)
        vecs = rng.standard_normal((10, 4)).astype(np.float32)
        # PCA that projects to 2d (take first 2 components)
        pca_matrix = np.eye(4, dtype=np.float32)[:2]  # 2x4
        pca_mean = np.zeros(4, dtype=np.float32)
        out = _normalize_for_search(
            vecs, 'vggish', 'concat2',
            pca_matrix=pca_matrix, pca_mean=pca_mean,
        )
        assert out.shape == (10, 2)
        # Each output should be unit norm
        norms = np.linalg.norm(out, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-6)

    def test_single_vector_input(self):
        """Works with a single 1d vector input."""
        vec = np.array([3.0, 4.0], dtype=np.float32)
        out = _normalize_for_search(vec, 'vggish', 'average')
        assert out.ndim == 1
        np.testing.assert_allclose(out, [0.6, 0.8], atol=1e-6)

    def test_zero_vector_handled(self):
        """Zero vector doesn't cause division by zero."""
        vecs = np.zeros((1, 128), dtype=np.float32)
        out = _normalize_for_search(vecs, 'vggish', 'average')
        assert not np.any(np.isnan(out))
        np.testing.assert_allclose(out, 0.0)


# ================================================================
# _slerp
# ================================================================

class TestSlerp:
    """Test spherical linear interpolation."""

    def test_endpoints(self):
        """t=0 returns a, t=1 returns b."""
        a = np.array([1.0, 0.0], dtype=np.float32)
        b = np.array([0.0, 1.0], dtype=np.float32)
        np.testing.assert_allclose(_slerp(a, b, 0.0), a, atol=1e-6)
        np.testing.assert_allclose(_slerp(a, b, 1.0), b, atol=1e-6)

    def test_midpoint_unit_norm(self):
        """Midpoint should have unit norm."""
        a = np.array([1.0, 0.0], dtype=np.float32)
        b = np.array([0.0, 1.0], dtype=np.float32)
        mid = _slerp(a, b, 0.5)
        np.testing.assert_allclose(np.linalg.norm(mid), 1.0, atol=1e-6)

    def test_midpoint_direction(self):
        """Midpoint between orthogonal unit vectors is at 45 degrees."""
        a = np.array([1.0, 0.0], dtype=np.float32)
        b = np.array([0.0, 1.0], dtype=np.float32)
        mid = _slerp(a, b, 0.5)
        expected = np.array([1.0, 1.0]) / np.sqrt(2)
        np.testing.assert_allclose(mid, expected, atol=1e-5)

    def test_same_vector(self):
        """Slerp between identical vectors returns that vector."""
        a = np.array([0.6, 0.8], dtype=np.float32)
        out = _slerp(a, a, 0.5)
        np.testing.assert_allclose(out, a, atol=1e-5)

    def test_high_dimensional(self):
        """Works in 128d and maintains unit norm."""
        rng = np.random.default_rng(42)
        a = rng.standard_normal(128).astype(np.float32)
        a /= np.linalg.norm(a)
        b = rng.standard_normal(128).astype(np.float32)
        b /= np.linalg.norm(b)

        for t in [0.0, 0.25, 0.5, 0.75, 1.0]:
            out = _slerp(a, b, t)
            np.testing.assert_allclose(np.linalg.norm(out), 1.0, atol=1e-5)


# ================================================================
# Sidecar I/O
# ================================================================

class TestSidecar:
    """Test sidecar read/write/version handling."""

    def _make_sidecar_data(self):
        """Create valid v2 sidecar data."""
        return {
            'version': SIDECAR_VERSION,
            'file': '/path/to/audio.wav',
            'file_mtime': 1234567890.0,
            'analyses': {
                'vggish': {
                    'settings_hash': 'abc123',
                    'sample_rate': 16000,
                    'window': 1.0,
                    'hop': 0.5,
                    'dim': 128,
                    'vectors': [[0.1] * 128, [0.2] * 128],
                    'starts': [0.0, 0.5],
                    'ends': [1.0, 1.5],
                },
            },
        }

    def test_roundtrip_msgpack(self, tmp_path):
        """Write and read back a msgpack sidecar."""
        data = self._make_sidecar_data()
        path = tmp_path / 'test.audiodb.msgpack'
        write_sidecar(path, data)
        loaded = read_sidecar(path)
        assert loaded['version'] == SIDECAR_VERSION
        assert loaded['file'] == data['file']
        assert 'vggish' in loaded['analyses']
        assert len(loaded['analyses']['vggish']['vectors']) == 2

    def test_roundtrip_json(self, tmp_path):
        """Write and read back a JSON sidecar."""
        data = self._make_sidecar_data()
        path = tmp_path / 'test.json'
        write_sidecar(path, data)
        loaded = read_sidecar(path)
        assert loaded['version'] == SIDECAR_VERSION

    def test_wrong_version_raises(self, tmp_path):
        """Reading a sidecar with wrong version raises ValueError."""
        data = self._make_sidecar_data()
        data['version'] = 999
        path = tmp_path / 'test.audiodb.msgpack'
        import msgpack
        with open(path, 'wb') as f:
            msgpack.pack(data, f, use_bin_type=True)
        with pytest.raises(ValueError, match="version mismatch"):
            read_sidecar(path)

    def test_update_sidecar_creates_new(self, tmp_path):
        """update_sidecar creates a new sidecar file."""
        audio = tmp_path / 'test.wav'
        audio.write_bytes(b'RIFF')  # dummy audio

        result = {
            'settings_hash': 'hash1',
            'vectors': [[1.0] * 128],
            'starts': [0.0],
            'ends': [1.0],
        }
        out = update_sidecar(audio, 'vggish', result)
        assert out.exists()
        data = read_sidecar(out)
        assert 'vggish' in data['analyses']

    def test_update_sidecar_merges_models(self, tmp_path):
        """update_sidecar preserves existing model when adding another."""
        audio = tmp_path / 'test.wav'
        audio.write_bytes(b'RIFF')

        vggish_result = {
            'settings_hash': 'vhash',
            'vectors': [[1.0] * 128],
            'starts': [0.0],
            'ends': [1.0],
        }
        mel_result = {
            'settings_hash': 'mhash',
            'vectors': [[2.0] * 128],
            'starts': [0.0],
            'ends': [1.0],
        }

        update_sidecar(audio, 'vggish', vggish_result)
        update_sidecar(audio, 'mel', mel_result)

        out = audio.with_suffix('.wav.audiodb.msgpack')
        data = read_sidecar(out)
        assert 'vggish' in data['analyses']
        assert 'mel' in data['analyses']
        assert data['analyses']['vggish']['settings_hash'] == 'vhash'
        assert data['analyses']['mel']['settings_hash'] == 'mhash'

    def test_update_sidecar_handles_corruption(self, tmp_path):
        """update_sidecar replaces corrupted sidecar instead of crashing."""
        audio = tmp_path / 'test.wav'
        audio.write_bytes(b'RIFF')

        # Write garbage to the sidecar path
        corrupt = audio.with_suffix('.wav.audiodb.msgpack')
        corrupt.write_bytes(b'\x00\xff\xfe\xfd garbage data')

        result = {
            'settings_hash': 'hash1',
            'vectors': [[1.0] * 128],
            'starts': [0.0],
            'ends': [1.0],
        }
        out = update_sidecar(audio, 'vggish', result)
        data = read_sidecar(out)
        assert data['version'] == SIDECAR_VERSION
        assert 'vggish' in data['analyses']


# ================================================================
# Config hashes
# ================================================================

class TestConfigHashes:
    """Test settings hash computation."""

    def test_hash_deterministic(self):
        """Same config produces same hash."""
        h1 = model_settings_hash('vggish')
        h2 = model_settings_hash('vggish')
        assert h1 == h2

    def test_different_models_different_hashes(self):
        """Different models produce different hashes."""
        assert model_settings_hash('vggish') != model_settings_hash('mel')

    def test_unknown_model_raises(self):
        """Unknown model name raises ValueError."""
        with pytest.raises(ValueError, match="Unknown model"):
            model_settings_hash('nonexistent')

    def test_all_models_have_configs(self):
        """Every model in MODEL_CONFIGS can produce a hash."""
        for model_name in MODEL_CONFIGS:
            h = model_settings_hash(model_name)
            assert isinstance(h, str)
            assert len(h) == 32  # md5 hex digest


# ================================================================
# should_analyze
# ================================================================

class TestShouldAnalyze:
    """Test skip logic for incremental analysis."""

    def test_no_sidecar_returns_true(self, tmp_path):
        """File with no sidecar should be analyzed."""
        audio = tmp_path / 'test.wav'
        audio.write_bytes(b'RIFF')
        assert should_analyze(audio, 'vggish', 'somehash') is True

    def test_matching_sidecar_returns_false(self, tmp_path):
        """File with matching sidecar should be skipped."""
        audio = tmp_path / 'test.wav'
        audio.write_bytes(b'RIFF')

        result = {
            'settings_hash': 'target_hash',
            'vectors': [[1.0] * 128],
            'starts': [0.0],
            'ends': [1.0],
        }
        update_sidecar(audio, 'vggish', result)
        assert should_analyze(audio, 'vggish', 'target_hash') is False

    def test_hash_mismatch_returns_true(self, tmp_path):
        """File with different hash should be re-analyzed."""
        audio = tmp_path / 'test.wav'
        audio.write_bytes(b'RIFF')

        result = {
            'settings_hash': 'old_hash',
            'vectors': [[1.0] * 128],
            'starts': [0.0],
            'ends': [1.0],
        }
        update_sidecar(audio, 'vggish', result)
        assert should_analyze(audio, 'vggish', 'new_hash') is True

    def test_missing_model_returns_true(self, tmp_path):
        """File with sidecar but missing model should be analyzed."""
        audio = tmp_path / 'test.wav'
        audio.write_bytes(b'RIFF')

        result = {
            'settings_hash': 'hash1',
            'vectors': [[1.0] * 128],
            'starts': [0.0],
            'ends': [1.0],
        }
        update_sidecar(audio, 'vggish', result)
        assert should_analyze(audio, 'mel', 'mel_hash') is True

    def test_empty_vectors_returns_true(self, tmp_path):
        """File with empty vectors should be re-analyzed."""
        audio = tmp_path / 'test.wav'
        audio.write_bytes(b'RIFF')

        result = {
            'settings_hash': 'hash1',
            'vectors': [],
            'starts': [],
            'ends': [],
        }
        update_sidecar(audio, 'vggish', result)
        assert should_analyze(audio, 'vggish', 'hash1') is True
