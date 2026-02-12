"""Async OSC server — thin frontend over AudioDatabase.

Every handler is just: parse args -> call db method -> send reply.
No business logic lives here.
"""

import asyncio
import logging

from pythonosc.dispatcher import Dispatcher
from pythonosc.osc_server import AsyncIOOSCUDPServer
from pythonosc.udp_client import SimpleUDPClient

from .database import AudioDatabase

log = logging.getLogger(__name__)


class OSCHandler:
    """Translates OSC messages into AudioDatabase calls."""

    def __init__(self, db: AudioDatabase, reply_port: int = 57120):
        self.db = db
        self.reply_port = reply_port

    def _client(self, addr):
        host = addr[0] if isinstance(addr, tuple) else '127.0.0.1'
        return SimpleUDPClient(host, self.reply_port)

    def _send_results(self, client, results):
        for r in results:
            client.send_message('/result', [
                r['rank'], r['score'], r['file'],
                r['start'], r['end'], r['index_id'],
            ])
        client.send_message('/result/done', [len(results)])

    # --- Queries ---

    def handle_query_by_file(self, addr, _osc, *args):
        """/query/by_file <path> <time> [top_k] [skip_same]"""
        if len(args) < 2:
            return
        path = str(args[0])
        time_s = float(args[1])
        top_k = int(args[2]) if len(args) > 2 else 10
        skip_same = bool(args[3]) if len(args) > 3 else True

        async def _run():
            client = self._client(addr)
            try:
                results = await self.db.search_by_file(
                    path, time_s, top_k, skip_same,
                )
                self._send_results(client, results)
            except (FileNotFoundError, ValueError) as e:
                client.send_message('/error', [str(e)])

        asyncio.ensure_future(_run())

    def handle_query_by_index(self, addr, _osc, *args):
        """/query/by_index <index_id> [top_k]"""
        if not args:
            return
        index_id = int(args[0])
        top_k = int(args[1]) if len(args) > 1 else 10

        async def _run():
            client = self._client(addr)
            try:
                results = await self.db.search_by_index(
                    index_id, top_k,
                )
                self._send_results(client, results)
            except ValueError as e:
                client.send_message('/error', [str(e)])

        asyncio.ensure_future(_run())

    def handle_query_by_vector(self, addr, _osc, *args):
        """/query/by_vector <f1>...<f128> [top_k]"""
        if len(args) < 128:
            return
        import numpy as np
        vec = np.array(args[:128], dtype=np.float32)
        top_k = int(args[128]) if len(args) > 128 else 10

        async def _run():
            client = self._client(addr)
            results = await self.db.search(vec, top_k)
            self._send_results(client, results)

        asyncio.ensure_future(_run())

    def handle_query_random(self, addr, _osc, *args):
        """/query/random [count]"""
        count = int(args[0]) if args else 10

        async def _run():
            client = self._client(addr)
            results = await self.db.random(count)
            self._send_results(client, results)

        asyncio.ensure_future(_run())

    # --- Info ---

    def handle_stats(self, addr, _osc, *args):
        """/stats"""
        client = self._client(addr)
        client.send_message('/stats/reply', [
            self.db.n_vectors, self.db.n_files, 'IndexFlatIP',
        ])

    # --- Admin ---

    def handle_reload(self, addr, _osc, *args):
        """/reload"""
        async def _run():
            await self.db.reload()
            client = self._client(addr)
            client.send_message('/reload/done', [
                self.db.n_vectors, self.db.n_files,
            ])
        asyncio.ensure_future(_run())

    def handle_analyze(self, addr, _osc, *args):
        """/analyze [folder]"""
        folder = str(args[0]) if args else None
        if not folder:
            self._client(addr).send_message(
                '/error', ["No folder specified"],
            )
            return

        async def _run():
            client = self._client(addr)
            client.send_message(
                '/analyze/status', ["started", folder],
            )

            def on_progress(cur, total, msg):
                client.send_message(
                    '/analyze/progress', [cur, total, msg],
                )

            result = await self.db.analyze(
                folder, on_progress=on_progress,
            )
            client.send_message('/analyze/done', [
                "done",
                result['analyzed'],
                result['total'],
            ])

        asyncio.ensure_future(_run())

    def handle_build_index(self, addr, _osc, *args):
        """/build_index [folder]"""
        folder = str(args[0]) if args else None
        if not folder:
            self._client(addr).send_message(
                '/error', ["No folder specified"],
            )
            return

        async def _run():
            client = self._client(addr)
            client.send_message(
                '/build_index/status', ["started"],
            )

            def on_progress(cur, total, msg):
                client.send_message(
                    '/build_index/progress', [cur, total, msg],
                )

            stats = await self.db.build(
                folder, on_progress=on_progress,
            )
            client.send_message('/build_index/done', [
                "done",
                stats.get('n_vectors', 0),
                stats.get('n_files', 0),
            ])

        asyncio.ensure_future(_run())

    def handle_add(self, addr, _osc, *args):
        """/add <glob_or_path>"""
        if not args:
            return
        pattern = str(args[0])

        async def _run():
            client = self._client(addr)

            def on_progress(cur, total, msg):
                client.send_message(
                    '/add/progress', [cur, total, msg],
                )

            result = await self.db.add(
                pattern, on_progress=on_progress,
            )
            client.send_message('/add/done', [
                "done",
                result.get('n_added', 0),
                self.db.n_vectors,
            ])

        asyncio.ensure_future(_run())


def create_dispatcher(handler: OSCHandler) -> Dispatcher:
    """Wire up all OSC routes."""
    d = Dispatcher()
    routes = {
        "/query/by_file": handler.handle_query_by_file,
        "/query/by_index": handler.handle_query_by_index,
        "/query/by_vector": handler.handle_query_by_vector,
        "/query/random": handler.handle_query_random,
        "/stats": handler.handle_stats,
        "/reload": handler.handle_reload,
        "/analyze": handler.handle_analyze,
        "/build_index": handler.handle_build_index,
        "/add": handler.handle_add,
    }
    for path, fn in routes.items():
        d.map(path, fn, needs_reply_address=True)
    return d


async def run_server(
    port: int = 57140,
    reply_port: int = 57120,
    sounds_root: str = '.',
):
    """Start the OSC server and run forever."""
    db = AudioDatabase(sounds_root)
    await db.load()

    handler = OSCHandler(db, reply_port=reply_port)
    dispatcher = create_dispatcher(handler)

    server = AsyncIOOSCUDPServer(
        ('0.0.0.0', port), dispatcher,
        asyncio.get_event_loop(),
    )
    transport, protocol = await server.create_serve_endpoint()

    log.info(
        "OSC server listening on port %d (replies to %d)",
        port, reply_port,
    )
    n_idx = len(db.indexes)
    total_vecs = sum(idx.n_vectors for idx in db.indexes.values())
    log.info("Loaded %d indexes, %d total vectors", n_idx, total_vecs)

    try:
        await asyncio.Future()  # run forever
    finally:
        transport.close()
