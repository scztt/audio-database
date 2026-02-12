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
                r['file'], r['start'], r['end'], r['score'],
            ])
        client.send_message('/result/done', [len(results)])

    # --- Queries ---

    def handle_query_by_file(self, addr, _osc, *args):
        """/query/by_file <path> <time> [model] [scale] [mode] [top_k]"""
        if len(args) < 2:
            return
        path = str(args[0])
        time_s = float(args[1])
        model = str(args[2]) if len(args) > 2 else 'vggish'
        scale = str(args[3]) if len(args) > 3 else '2s'
        mode = str(args[4]) if len(args) > 4 else 'average'
        top_k = int(args[5]) if len(args) > 5 else 10

        async def _run():
            client = self._client(addr)
            try:
                results = await self.db.search(
                    path, time_s,
                    model=model, scale=scale, mode=mode,
                    max_results=top_k,
                )
                self._send_results(client, results)
            except (FileNotFoundError, ValueError) as e:
                client.send_message('/error', [str(e)])

        asyncio.ensure_future(_run())

    def handle_query_fused(self, addr, _osc, *args):
        """/query/fused <path> <time> [weight] [scale] [mode] [pool_k] [top_k]"""
        if len(args) < 2:
            return
        path = str(args[0])
        time_s = float(args[1])
        weight = float(args[2]) if len(args) > 2 else 0.5
        scale = str(args[3]) if len(args) > 3 else '2s'
        mode = str(args[4]) if len(args) > 4 else 'average'
        pool_k = int(args[5]) if len(args) > 5 else 75
        top_k = int(args[6]) if len(args) > 6 else 10

        async def _run():
            client = self._client(addr)
            try:
                results = await self.db.search_fused(
                    path, time_s,
                    weights=[weight, 1.0 - weight],
                    scale=scale, mode=mode,
                    pool_k=pool_k, max_results=top_k,
                )
                self._send_results(client, results)
            except (FileNotFoundError, ValueError) as e:
                client.send_message('/error', [str(e)])

        asyncio.ensure_future(_run())

    def handle_query_random(self, addr, _osc, *args):
        """/query/random [count] [model] [scale] [mode]"""
        count = int(args[0]) if len(args) > 0 else 10
        model = str(args[1]) if len(args) > 1 else 'vggish'
        scale = str(args[2]) if len(args) > 2 else '2s'
        mode = str(args[3]) if len(args) > 3 else 'average'

        async def _run():
            client = self._client(addr)
            results = await self.db.random(
                count, model=model, scale=scale, mode=mode,
            )
            self._send_results(client, results)

        asyncio.ensure_future(_run())

    # --- Interpolation ---

    def handle_interpolate(self, addr, _osc, *args):
        """/interpolate <fileA> <timeA> <fileB> <timeB> [steps] [weight] [scale] [mode]"""
        if len(args) < 4:
            return
        file_a = str(args[0])
        time_a = float(args[1])
        file_b = str(args[2])
        time_b = float(args[3])
        steps = int(args[4]) if len(args) > 4 else 20
        weight = float(args[5]) if len(args) > 5 else 0.5
        scale = str(args[6]) if len(args) > 6 else '2s'
        mode = str(args[7]) if len(args) > 7 else 'average'

        async def _run():
            client = self._client(addr)
            try:
                path = await self.db.interpolate(
                    (file_a, time_a), (file_b, time_b),
                    n_steps=steps,
                    weights=[weight, 1.0 - weight],
                    scale=scale, mode=mode,
                )
                for r in path:
                    client.send_message('/interpolate/result', [
                        r['step'], r['t'],
                        r['file'], r['start'], r['end'], r['score'],
                    ])
                client.send_message('/interpolate/done', [len(path)])
            except (FileNotFoundError, ValueError) as e:
                client.send_message('/error', [str(e)])

        asyncio.ensure_future(_run())

    # --- Info ---

    def handle_stats(self, addr, _osc, *args):
        """/stats"""
        client = self._client(addr)
        s = self.db.stats
        client.send_message('/stats/reply', [
            s['n_indexes'],
            s['sounds_root'],
        ])
        for name, info in s.get('indexes', {}).items():
            client.send_message('/stats/index', [
                name, info['n_vectors'], info['n_files'], info['dim'],
            ])
        client.send_message('/stats/done', [s['n_indexes']])

    # --- Admin ---

    def handle_reload(self, addr, _osc, *args):
        """/reload"""
        async def _run():
            await self.db.reload()
            client = self._client(addr)
            s = self.db.stats
            total_vecs = sum(
                i['n_vectors'] for i in s.get('indexes', {}).values()
            )
            client.send_message('/reload/done', [
                s['n_indexes'], total_vecs,
            ])
        asyncio.ensure_future(_run())

    def handle_analyze(self, addr, _osc, *args):
        """/analyze <folder>"""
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
                stats.get('total_vectors', 0),
                stats.get('built', 0),
            ])

        asyncio.ensure_future(_run())


def create_dispatcher(handler: OSCHandler) -> Dispatcher:
    """Wire up all OSC routes."""
    d = Dispatcher()
    routes = {
        "/query/by_file": handler.handle_query_by_file,
        "/query/fused": handler.handle_query_fused,
        "/query/random": handler.handle_query_random,
        "/interpolate": handler.handle_interpolate,
        "/stats": handler.handle_stats,
        "/reload": handler.handle_reload,
        "/analyze": handler.handle_analyze,
        "/build_index": handler.handle_build_index,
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
