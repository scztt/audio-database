"""Typer CLI — thin frontend over AudioDatabase.

Every command is just: parse args -> call db method -> print output.
No business logic lives here.
"""

import asyncio
import logging
import sys
from pathlib import Path
from typing import List, Optional

import typer
from tqdm import tqdm

from .database import AudioDatabase

app = typer.Typer(
    name="audio-db",
    help="Audio similarity search with FAISS + VGGish.",
    add_completion=False,
)
server_app = typer.Typer(
    name="server",
    help="Manage background server instances (LaunchAgent).",
)
app.add_typer(server_app)


def _run(coro):
    """Run an async coroutine from sync CLI context."""
    return asyncio.run(coro)


def _make_db(
    index_dir: str = 'data',
    config: str = 'config.toml',
) -> AudioDatabase:
    return AudioDatabase(index_dir, config_path=config)


def _progress_bar(desc="Processing"):
    """Return (bar, callback) for use with db methods."""
    bar = tqdm(desc=desc, unit="file")

    def on_progress(cur, total, msg):
        bar.total = total
        bar.n = cur
        bar.set_postfix_str(msg)
        bar.refresh()

    return bar, on_progress


# --- Top-level commands ---


@app.command()
def analyze(
    folder: str = typer.Argument(..., help="Folder of audio files"),
    index_dir: str = typer.Option("data", help="Index directory"),
    config: str = typer.Option("config.toml", help="Config file"),
):
    """Analyze audio files and write sidecar features."""
    async def _run_analyze():
        db = _make_db(index_dir, config)
        bar, on_progress = _progress_bar("Analyzing")
        result = await db.analyze(folder, on_progress=on_progress)
        bar.close()
        typer.echo(
            f"Done: {result['analyzed']} analyzed, "
            f"{result['skipped']} skipped, "
            f"{result['total']} total"
        )

    _run(_run_analyze())


@app.command("build-index")
def build_index(
    folder: str = typer.Argument(..., help="Root folder with sidecars"),
    index_dir: str = typer.Option("data", help="Index directory"),
    config: str = typer.Option("config.toml", help="Config file"),
):
    """Build FAISS index from analyzed sidecar files."""
    async def _run_build():
        db = _make_db(index_dir, config)
        bar, on_progress = _progress_bar("Building index")
        stats = await db.build(folder, on_progress=on_progress)
        bar.close()
        typer.echo(
            f"Done: {stats['n_vectors']} vectors, "
            f"{stats['n_files']} files, "
            f"{stats.get('index_mb', 0):.1f} MB, "
            f"{stats.get('build_time', 0):.1f}s"
        )

    _run(_run_build())


@app.command()
def add(
    pattern: str = typer.Argument(..., help="File path or glob"),
    index_dir: str = typer.Option("data", help="Index directory"),
    config: str = typer.Option("config.toml", help="Config file"),
):
    """Analyze + add files to the live index."""
    async def _run_add():
        db = _make_db(index_dir, config)
        await db.load()
        bar, on_progress = _progress_bar("Adding")
        result = await db.add(pattern, on_progress=on_progress)
        bar.close()
        typer.echo(
            f"Done: +{result.get('n_added', 0)} vectors, "
            f"total={result.get('n_total', 0)}"
        )

    _run(_run_add())


@app.command("find-similar")
def find_similar(
    path: str = typer.Argument(..., help="Audio file to query"),
    time: float = typer.Option(0.0, "--start", "-t", help="Time in seconds"),
    top_k: int = typer.Option(10, "-k", help="Number of results"),
    all_windows: bool = typer.Option(False, "--all-windows", help="Show all windows, not just best per file"),
    index_dir: str = typer.Option("data", help="Index directory"),
    config: str = typer.Option("config.toml", help="Config file"),
):
    """Find similar sounds to a moment in a file."""
    async def _run_search():
        db = _make_db(index_dir, config)
        await db.load()
        results = await db.search_by_file(
            path, time, top_k, unique_files=not all_windows,
        )
        for r in results:
            typer.echo(
                f"  {r['rank']:2d}  "
                f"score={r['score']:.4f}  "
                f"{r['file']}  "
                f"@{r['start']:.1f}-{r['end']:.1f}s"
            )

    _run(_run_search())


@app.command()
def benchmark(
    index_dir: str = typer.Option("data", help="Index directory"),
    n_queries: int = typer.Option(100, help="Number of queries"),
    top_k: int = typer.Option(5, help="Results per query"),
):
    """Benchmark search performance."""
    import time as time_mod
    import numpy as np

    async def _run_bench():
        db = _make_db(index_dir)
        await db.load()
        if db.n_vectors == 0:
            typer.echo("Empty index — nothing to benchmark.")
            raise typer.Exit(1)

        typer.echo(
            f"Index: {db.n_vectors} vectors, "
            f"{db.n_files} files"
        )

        # Self-retrieval accuracy
        n_test = min(n_queries, db.n_vectors)
        ids = np.random.choice(db.n_vectors, n_test, replace=False)
        hits = 0
        for idx in ids:
            vec = db.get_vector(int(idx))
            results = await db.search(vec, top_k)
            if results and results[0]['index_id'] == int(idx):
                hits += 1
        typer.echo(
            f"Self-retrieval: {hits}/{n_test} "
            f"({100 * hits / n_test:.1f}%)"
        )

        # Latency
        latencies = []
        for idx in ids:
            vec = db.get_vector(int(idx))
            t0 = time_mod.perf_counter()
            await db.search(vec, top_k)
            latencies.append(time_mod.perf_counter() - t0)
        lat = np.array(latencies) * 1000
        typer.echo(
            f"Latency: p50={np.median(lat):.2f}ms "
            f"p95={np.percentile(lat, 95):.2f}ms "
            f"mean={lat.mean():.2f}ms"
        )

    _run(_run_bench())


@app.command("random-query")
def random_query(
    top_k: int = typer.Option(8, "-k", help="Number of results"),
    index_dir: str = typer.Option("data", help="Index directory"),
    config: str = typer.Option("config.toml", help="Config file"),
):
    """Pick a random file + time from the index and find similar sounds."""
    import numpy as np

    async def _run_random():
        db = _make_db(index_dir, config)
        await db.load()
        if db.n_vectors == 0:
            typer.echo("Empty index.")
            raise typer.Exit(1)

        # Pick a random vector from the index
        idx = int(np.random.randint(0, db.n_vectors))
        fpath = db.files[db.file_idx[idx]]
        start = float(db.start[idx])
        end = float(db.end[idx])

        basename = Path(fpath).name
        typer.echo(f"Random pick: {basename} @{start:.1f}-{end:.1f}s")
        typer.echo(f"  full path: {fpath}")
        typer.echo()

        results = await db.search_by_index(idx, top_k)
        # Skip self (rank 0 is usually the query itself)
        shown = 0
        for r in results:
            if r['index_id'] == idx:
                continue
            typer.echo(
                f"  {shown:2d}  "
                f"score={r['score']:.4f}  "
                f"{r['file']}  "
                f"@{r['start']:.1f}-{r['end']:.1f}s"
            )
            shown += 1

    _run(_run_random())


@app.command("run-server")
def run_server(
    port: int = typer.Option(57140, help="OSC listen port"),
    reply_port: int = typer.Option(57120, help="OSC reply port"),
    index_dir: str = typer.Option("data", help="Index directory"),
    config: str = typer.Option("config.toml", help="Config file"),
):
    """Run the OSC server in the foreground."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    from .osc_api import run_server as _run_osc

    _run(_run_osc(
        port=port, reply_port=reply_port,
        index_dir=index_dir, config_path=config,
    ))


# --- Server subcommands (LaunchAgent management) ---


@server_app.command("start")
def server_start(
    name: str = typer.Option("audiodb", help="Instance name"),
    port: int = typer.Option(57140, help="OSC listen port"),
    reply_port: int = typer.Option(57120, help="OSC reply port"),
    index_dir: str = typer.Option("data", help="Index directory"),
    config: str = typer.Option("config.toml", help="Config file"),
):
    """Start a background server instance (LaunchAgent)."""
    from . import daemon
    result = daemon.start(
        name, port=port, reply_port=reply_port,
        index_dir=index_dir, config=config,
    )
    if result['status'] == 'error':
        typer.echo(f"Error: {result['message']}", err=True)
        raise typer.Exit(1)
    typer.echo(f"Started '{name}' on port {port}")
    typer.echo(f"  plist: {result['plist']}")
    typer.echo(f"  log:   {result['log']}")


@server_app.command("stop")
def server_stop(
    name: str = typer.Option("audiodb", help="Instance name"),
):
    """Stop a background server instance."""
    from . import daemon
    result = daemon.stop(name)
    if result['status'] == 'not_found':
        typer.echo(f"No instance '{name}' found.", err=True)
        raise typer.Exit(1)
    typer.echo(f"Stopped '{name}'")


@server_app.command("status")
def server_status(
    name: str = typer.Option("audiodb", help="Instance name"),
):
    """Check if a server instance is running."""
    from . import daemon
    info = daemon.status(name)
    if not info['plist_exists']:
        typer.echo(f"No instance '{name}' configured.")
        raise typer.Exit(1)
    status = "running" if info['running'] else "stopped"
    typer.echo(f"{name}: {status}")
    if info.get('pid'):
        typer.echo(f"  pid:  {info['pid']}")
    if info.get('port'):
        typer.echo(f"  port: {info['port']}")
    typer.echo(f"  log:  {info['log']}")


@server_app.command("log")
def server_log(
    name: str = typer.Option("audiodb", help="Instance name"),
    lines: int = typer.Option(50, "-n", help="Number of lines"),
    follow: bool = typer.Option(False, "-f", help="Follow log"),
):
    """View server log output."""
    from . import daemon
    import subprocess
    log_file = daemon.log_path(name)
    if not log_file.exists():
        typer.echo(f"No log file at {log_file}")
        raise typer.Exit(1)
    cmd = ["tail", f"-n{lines}"]
    if follow:
        cmd.append("-f")
    cmd.append(str(log_file))
    subprocess.run(cmd)


@server_app.command("list")
def server_list():
    """List all audiodb server instances."""
    from . import daemon
    instances = daemon.list_instances()
    if not instances:
        typer.echo("No instances found.")
        return
    for info in instances:
        status = "running" if info['running'] else "stopped"
        port = info.get('port', '?')
        pid = info.get('pid', '-')
        typer.echo(
            f"  {info['name']:20s} "
            f"{status:8s} "
            f"port={port}  pid={pid}"
        )
