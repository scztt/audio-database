"""
Async OSC server for audio similarity queries.

Loads FAISS index on startup, handles queries via OSC.
Also supports triggering analysis and index rebuilds from SuperCollider.

Usage:
    pdm run python3 osc_server.py [--port 57140] [--index-dir data] [--sounds-root /path/to/sounds]
"""

import asyncio
import argparse
import json
import logging
import subprocess
import sys
import time
from pathlib import Path

import faiss
import numpy as np
from pythonosc.dispatcher import Dispatcher
from pythonosc.osc_server import AsyncIOOSCUDPServer
from pythonosc.udp_client import SimpleUDPClient

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
log = logging.getLogger(__name__)

AUDIO_EXTS = {'.wav', '.aiff', '.aif', '.flac', '.mp3'}


class AudioIndex:
    """Holds the FAISS index + metadata in memory."""

    def __init__(self, index_dir='data'):
        self.index_dir = Path(index_dir)
        self.index = None
        self.files = []
        self.file_idx = None
        self.start = None
        self.end = None

    def load(self):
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
        log.info("Loaded index: %d vectors, %d files in %.3fs", self.index.ntotal, len(self.files), elapsed)
        return True

    def reload(self):
        self.load()

    @property
    def n_vectors(self):
        return self.index.ntotal if self.index else 0

    @property
    def n_files(self):
        return len(self.files)

    def search(self, query_vec, top_k=10, skip_file=None):
        """Search index. query_vec: (128,) float32. Returns list of result dicts."""
        if self.index is None:
            return []

        vec = query_vec.astype(np.float32)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        vec = vec.reshape(1, -1)

        search_k = top_k * 3 if skip_file else top_k
        scores, indices = self.index.search(vec, min(search_k, self.index.ntotal))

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

    def get_vector(self, index_id):
        """Reconstruct a vector by its index ID."""
        if self.index is None or index_id < 0 or index_id >= self.index.ntotal:
            return None
        return self.index.reconstruct(int(index_id))

    def random_entries(self, count=10):
        """Return random entries from the index."""
        if self.index is None:
            return []
        ids = np.random.randint(0, self.index.ntotal, size=count)
        results = []
        for idx in ids:
            results.append({
                'rank': len(results),
                'score': 0.0,
                'file': self.files[self.file_idx[idx]],
                'start': float(self.start[idx]),
                'end': float(self.end[idx]),
                'index_id': int(idx),
            })
        return results


class OSCHandler:
    """Handles OSC messages, dispatches to AudioIndex."""

    def __init__(self, audio_index, reply_port=57120, sounds_root=None, config_path='config.toml'):
        self.idx = audio_index
        self.reply_port = reply_port
        self.sounds_root = sounds_root
        self.config_path = config_path
        self._analyze_task = None
        self._build_task = None
        self._loop = None

    def _get_client(self, addr):
        """Get a UDP client to reply to the sender."""
        return SimpleUDPClient(addr[0] if isinstance(addr, tuple) else '127.0.0.1', self.reply_port)

    def _send_results(self, client, results):
        for r in results:
            client.send_message('/result', [
                r['rank'], r['score'], r['file'],
                r['start'], r['end'], r['index_id'],
            ])
        client.send_message('/result/done', [len(results)])

    # --- Query handlers ---

    def handle_query_by_file(self, addr, *args):
        """OSC: /query/by_file <path> <time> [top_k] [skip_same]"""
        if len(args) < 2:
            log.warning("/query/by_file needs at least <path> <time>")
            return

        fpath = str(args[0])
        query_time = float(args[1])
        top_k = int(args[2]) if len(args) > 2 else 10
        skip_same = bool(args[3]) if len(args) > 3 else True

        # Load sidecar
        sidecar = Path(fpath + '.json') if not fpath.endswith('.json') else Path(fpath)
        if not Path(fpath).suffix.endswith('.json'):
            sidecar = Path(fpath).with_suffix(Path(fpath).suffix + '.json')

        if not sidecar.exists():
            log.warning("Sidecar not found: %s", sidecar)
            client = self._get_client(addr)
            client.send_message('/error', [f"Sidecar not found: {sidecar}"])
            return

        with open(sidecar, 'r') as f:
            data = json.load(f)

        # Find feature at time
        query_vec = self._feature_for_time(data['features'], query_time)
        if query_vec is None:
            client = self._get_client(addr)
            client.send_message('/error', ["No feature at requested time"])
            return

        skip_file = data.get('audio_file', fpath) if skip_same else None
        results = self.idx.search(query_vec, top_k, skip_file=skip_file)

        client = self._get_client(addr)
        self._send_results(client, results)
        log.info("/query/by_file %s @%.1fs -> %d results", Path(fpath).name, query_time, len(results))

    def handle_query_by_index(self, addr, *args):
        """OSC: /query/by_index <index_id> [top_k]"""
        if len(args) < 1:
            return
        index_id = int(args[0])
        top_k = int(args[1]) if len(args) > 1 else 10

        vec = self.idx.get_vector(index_id)
        if vec is None:
            client = self._get_client(addr)
            client.send_message('/error', [f"Invalid index_id: {index_id}"])
            return

        results = self.idx.search(vec, top_k)
        client = self._get_client(addr)
        self._send_results(client, results)
        log.info("/query/by_index %d -> %d results", index_id, len(results))

    def handle_query_by_vector(self, addr, *args):
        """OSC: /query/by_vector <f1> <f2> ... <f128> [top_k]"""
        if len(args) < 128:
            log.warning("/query/by_vector needs 128 floats + optional top_k")
            return
        vec = np.array(args[:128], dtype=np.float32)
        top_k = int(args[128]) if len(args) > 128 else 10

        results = self.idx.search(vec, top_k)
        client = self._get_client(addr)
        self._send_results(client, results)
        log.info("/query/by_vector -> %d results", len(results))

    def handle_query_random(self, addr, *args):
        """OSC: /query/random [count]"""
        count = int(args[0]) if args else 10
        results = self.idx.random_entries(count)
        client = self._get_client(addr)
        self._send_results(client, results)
        log.info("/query/random -> %d results", len(results))

    def handle_stats(self, addr, *args):
        """OSC: /stats"""
        client = self._get_client(addr)
        client.send_message('/stats/reply', [
            self.idx.n_vectors,
            self.idx.n_files,
            'IndexFlatIP',
        ])
        log.info("/stats -> %d vectors, %d files", self.idx.n_vectors, self.idx.n_files)

    # --- Admin handlers ---

    def handle_reload(self, addr, *args):
        """OSC: /reload — reload FAISS index from disk."""
        self.idx.reload()
        client = self._get_client(addr)
        client.send_message('/reload/done', [self.idx.n_vectors, self.idx.n_files])
        log.info("/reload -> %d vectors", self.idx.n_vectors)

    def handle_analyze(self, addr, *args):
        """OSC: /analyze [folder] — trigger analysis in background."""
        folder = str(args[0]) if args else self.sounds_root
        if not folder:
            client = self._get_client(addr)
            client.send_message('/error', ["No folder specified and no --sounds-root set"])
            return

        if self._analyze_task and not self._analyze_task.done():
            client = self._get_client(addr)
            client.send_message('/analyze/status', ["already_running"])
            return

        async def _run():
            client = self._get_client(addr)
            client.send_message('/analyze/status', ["started", folder])
            log.info("/analyze started: %s", folder)
            proc = await asyncio.create_subprocess_exec(
                sys.executable, 'analyze_audio.py', 'analyze', folder,
                '--config', self.config_path,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await proc.communicate()
            status = "done" if proc.returncode == 0 else "error"
            output = stdout.decode().strip().split('\n')[-1] if stdout else ""
            client.send_message('/analyze/done', [status, output])
            log.info("/analyze %s: %s", status, output)

        self._analyze_task = asyncio.ensure_future(_run())

    def handle_build_index(self, addr, *args):
        """OSC: /build_index [folder] — rebuild FAISS index from sidecars."""
        folder = str(args[0]) if args else self.sounds_root
        if not folder:
            client = self._get_client(addr)
            client.send_message('/error', ["No folder specified"])
            return

        if self._build_task and not self._build_task.done():
            client = self._get_client(addr)
            client.send_message('/build_index/status', ["already_running"])
            return

        async def _run():
            client = self._get_client(addr)
            client.send_message('/build_index/status', ["started"])
            log.info("/build_index started: %s", folder)
            proc = await asyncio.create_subprocess_exec(
                sys.executable, 'analyze_audio.py', 'build-index', folder,
                '--output-dir', str(self.idx.index_dir),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await proc.communicate()
            if proc.returncode == 0:
                self.idx.reload()
                client.send_message('/build_index/done', [
                    "done", self.idx.n_vectors, self.idx.n_files,
                ])
                log.info("/build_index done: %d vectors", self.idx.n_vectors)
            else:
                err = stderr.decode().strip().split('\n')[-1] if stderr else "unknown error"
                client.send_message('/build_index/done', ["error", err])
                log.error("/build_index error: %s", err)

        self._build_task = asyncio.ensure_future(_run())

    def handle_add_file(self, addr, *args):
        """OSC: /add_file <audio_path> — analyze a single file and add to index."""
        if not args:
            return
        audio_path = str(args[0])

        async def _run():
            client = self._get_client(addr)
            log.info("/add_file: %s", audio_path)

            # Analyze
            proc = await asyncio.create_subprocess_exec(
                sys.executable, 'analyze_audio.py', 'analyze',
                str(Path(audio_path).parent),
                '--config', self.config_path,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            await proc.communicate()

            # Check sidecar was created
            sidecar = Path(audio_path).with_suffix(Path(audio_path).suffix + '.json')
            if not sidecar.exists():
                client.send_message('/add_file/done', ["error", "analysis failed"])
                return

            # Add vectors to index
            with open(sidecar, 'r') as f:
                data = json.load(f)

            if not data.get('features'):
                client.send_message('/add_file/done', ["error", "no features"])
                return

            audio_file = data.get('audio_file', audio_path)

            # Add to file list if new
            if audio_file not in self.idx.files:
                self.idx.files.append(audio_file)
            fidx = self.idx.files.index(audio_file)

            new_vecs = []
            new_file_idx = []
            new_starts = []
            new_ends = []
            for feat in data['features']:
                vec = np.asarray(feat['feature'], dtype=np.float32).flatten()
                norm = np.linalg.norm(vec)
                if norm > 0:
                    vec = vec / norm
                new_vecs.append(vec)
                new_file_idx.append(fidx)
                new_starts.append(feat['start'])
                new_ends.append(feat['end'])

            X = np.stack(new_vecs).astype(np.float32)
            self.idx.index.add(X)

            # Extend metadata arrays
            self.idx.file_idx = np.concatenate([self.idx.file_idx, np.array(new_file_idx, dtype=np.int32)])
            self.idx.start = np.concatenate([self.idx.start, np.array(new_starts, dtype=np.float32)])
            self.idx.end = np.concatenate([self.idx.end, np.array(new_ends, dtype=np.float32)])

            client.send_message('/add_file/done', [
                "done", audio_file, len(new_vecs), self.idx.n_vectors,
            ])
            log.info("/add_file done: +%d vectors, total=%d", len(new_vecs), self.idx.n_vectors)

        asyncio.ensure_future(_run())

    # --- Helpers ---

    @staticmethod
    def _feature_for_time(features, t):
        best_feat = None
        best_dist = float('inf')
        for f in features:
            if f['start'] <= t < f['end']:
                return np.asarray(f['feature'], dtype=np.float32).flatten()
            f_center = (f['start'] + f['end']) / 2
            dist = abs(f_center - t)
            if dist < best_dist:
                best_feat = np.asarray(f['feature'], dtype=np.float32).flatten()
                best_dist = dist
        return best_feat


async def main():
    parser = argparse.ArgumentParser(description="Audio similarity OSC server")
    parser.add_argument('--port', type=int, default=57140, help="OSC listen port")
    parser.add_argument('--reply-port', type=int, default=57120, help="Port to send replies to (SC default)")
    parser.add_argument('--index-dir', default='data', help="FAISS index directory")
    parser.add_argument('--sounds-root', default=None, help="Default sounds root for analyze/build commands")
    parser.add_argument('--config', default='config.toml', help="Config file path")
    args = parser.parse_args()

    # Load index
    audio_idx = AudioIndex(args.index_dir)
    audio_idx.load()

    handler = OSCHandler(
        audio_idx,
        reply_port=args.reply_port,
        sounds_root=args.sounds_root,
        config_path=args.config,
    )

    # Set up dispatcher
    dispatcher = Dispatcher()
    dispatcher.map("/query/by_file", handler.handle_query_by_file, needs_reply_address=True)
    dispatcher.map("/query/by_index", handler.handle_query_by_index, needs_reply_address=True)
    dispatcher.map("/query/by_vector", handler.handle_query_by_vector, needs_reply_address=True)
    dispatcher.map("/query/random", handler.handle_query_random, needs_reply_address=True)
    dispatcher.map("/stats", handler.handle_stats, needs_reply_address=True)
    dispatcher.map("/reload", handler.handle_reload, needs_reply_address=True)
    dispatcher.map("/analyze", handler.handle_analyze, needs_reply_address=True)
    dispatcher.map("/build_index", handler.handle_build_index, needs_reply_address=True)
    dispatcher.map("/add_file", handler.handle_add_file, needs_reply_address=True)

    server = AsyncIOOSCUDPServer(
        ('0.0.0.0', args.port), dispatcher, asyncio.get_event_loop(),
    )
    transport, protocol = await server.create_serve_endpoint()

    log.info("OSC server listening on port %d (replies to port %d)", args.port, args.reply_port)
    log.info("Index: %d vectors, %d files", audio_idx.n_vectors, audio_idx.n_files)
    log.info("Endpoints: /query/by_file, /query/by_index, /query/by_vector, /query/random")
    log.info("           /stats, /reload, /analyze, /build_index, /add_file")

    try:
        await asyncio.Future()  # run forever
    finally:
        transport.close()


if __name__ == '__main__':
    asyncio.run(main())
