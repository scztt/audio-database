"""Typer CLI — thin frontend over AudioDatabase.

Every command is just: parse args -> call db method -> print output.
No business logic lives here.
"""

import asyncio
import logging
from pathlib import Path
from typing import List, Optional

import typer
from tqdm import tqdm

from .database import AudioDatabase

app = typer.Typer(
    name="audio-db",
    help="Multi-model audio similarity search with FAISS.",
    add_completion=False,
)
server_app = typer.Typer(
    name="server",
    help="Manage background server instances (LaunchAgent).",
)
app.add_typer(server_app)

tidal_app = typer.Typer(
    name="tidal",
    help="Tidal interpolation: compose scores and render audio.",
)
app.add_typer(tidal_app)


def _run(coro):
    """Run an async coroutine from sync CLI context."""
    return asyncio.run(coro)


def _make_db(sounds_root: str = '.') -> AudioDatabase:
    return AudioDatabase(sounds_root)


def _progress_bar(desc="Processing"):
    """Return (bar, callback) for use with db methods."""
    bar = tqdm(desc=desc, unit="file")

    def on_progress(cur, total, msg, **kwargs):
        bar.total = total
        bar.n = cur
        bar.set_postfix_str(msg)
        bar.refresh()

    return bar, on_progress


def _duration_progress_bar(desc="Analyzing"):
    """Return (bar, callback) with duration-based ETA for analyze.

    ETA is computed from cumulative audio duration processed vs estimated total.
    Falls back to file-count progress if duration info isn't available yet.
    """
    bar = tqdm(desc=desc, unit="s", total=1, postfix="starting", bar_format=(
        "{desc}: {n:.0f}/~{total:.0f}s audio "
        "[{elapsed}<{remaining}, {postfix}]"
    ))
    def on_progress(cur, total, msg, **kwargs):
        dur = kwargs.get('duration_processed', 0.0)
        est_total = kwargs.get('estimated_total_duration', 0.0)

        if est_total > 0:
            bar.total = est_total
            bar.n = dur
        else:
            bar.total = total
            bar.n = cur

        bar.set_postfix_str(f"{cur}/{total} files, {msg}")
        bar.refresh()

    return bar, on_progress


# --- Top-level commands ---


@app.command()
def analyze(
    folder: str = typer.Argument(..., help="Folder of audio files"),
    models: Optional[List[str]] = typer.Option(
        None, "--model", "-m", help="Models to run (default: all)"),
):
    """Analyze audio files and write sidecar features."""
    async def _run_analyze():
        db = _make_db(folder)
        bar, on_progress = _duration_progress_bar("Analyzing")
        result = await db.analyze(
            folder, models=models or None, on_progress=on_progress,
        )
        bar.close()
        typer.echo(
            f"Done: {result['analyzed']} analyzed, "
            f"{result['skipped']} skipped, "
            f"{result['total']} total "
            f"(models: {', '.join(result['models'])})"
        )

    _run(_run_analyze())


@app.command("build-index")
def build_index(
    folder: str = typer.Argument(..., help="Root folder with sidecars"),
    models: Optional[List[str]] = typer.Option(
        None, "--model", "-m", help="Models to build (default: all)"),
    scales: Optional[List[str]] = typer.Option(
        None, "--scale", "-s", help="Time scales (default: 1s,2s,6s)"),
    modes: Optional[List[str]] = typer.Option(
        None, "--mode", help="Temporal modes (default: average,concat2)"),
):
    """Build FAISS indexes from analyzed sidecar files."""
    async def _run_build():
        db = _make_db(folder)
        bar, on_progress = _progress_bar("Building indexes")
        stats = await db.build(
            folder,
            models=models or None,
            scales=scales or None,
            modes=modes or None,
            on_progress=on_progress,
        )
        bar.close()
        typer.echo(
            f"Done: {stats['built']} indexes, "
            f"{stats['total_vectors']} total vectors, "
            f"{stats.get('build_time', 0):.1f}s"
        )

    _run(_run_build())


@app.command("find-similar")
def find_similar(
    path: str = typer.Argument(..., help="Audio file to query"),
    time: float = typer.Option(0.0, "--start", "-t", help="Time in seconds"),
    top_k: int = typer.Option(10, "-k", help="Number of results"),
    model: str = typer.Option("vggish", "--model", "-m", help="Model"),
    scale: str = typer.Option("2s", "--scale", "-s", help="Time scale"),
    mode: str = typer.Option("average", "--mode", help="Temporal mode"),
    min_sim: Optional[float] = typer.Option(
        None, "--min-similarity", help="Minimum cosine similarity"),
    sounds_root: str = typer.Option(".", "--root", "-r", help="Sounds root dir"),
):
    """Find similar sounds to a moment in a file (single model)."""
    async def _run_search():
        db = _make_db(sounds_root)
        await db.load(models=[model], scales=[scale], modes=[mode])
        results = await db.search(
            path, time, model=model, scale=scale, mode=mode,
            max_results=top_k, min_similarity=min_sim,
        )
        _print_results(results)

    _run(_run_search())


@app.command("search-fused")
def search_fused(
    path: str = typer.Argument(..., help="Audio file to query"),
    time: float = typer.Option(0.0, "--start", "-t", help="Time in seconds"),
    top_k: int = typer.Option(10, "-k", help="Number of results"),
    weight: float = typer.Option(0.5, "--weight", "-w",
                                 help="VGGish weight (0-1, mel gets 1-w)"),
    pool_k: int = typer.Option(75, "--pool-k", help="Adaptive pool size"),
    scale: str = typer.Option("2s", "--scale", "-s", help="Time scale"),
    mode: str = typer.Option("average", "--mode", help="Temporal mode"),
    sounds_root: str = typer.Option(".", "--root", "-r", help="Sounds root dir"),
):
    """Fused search across VGGish + Mel models."""
    async def _run_search():
        db = _make_db(sounds_root)
        await db.load(scales=[scale], modes=[mode])
        results = await db.search_fused(
            path, time,
            models=['vggish', 'mel'],
            weights=[weight, 1.0 - weight],
            scale=scale, mode=mode,
            pool_k=pool_k, max_results=top_k,
        )
        _print_results(results)

    _run(_run_search())


@app.command()
def interpolate(
    file_a: str = typer.Argument(..., help="Source A audio file"),
    time_a: float = typer.Argument(..., help="Source A time (seconds)"),
    file_b: str = typer.Argument(..., help="Source B audio file"),
    time_b: float = typer.Argument(..., help="Source B time (seconds)"),
    steps: int = typer.Option(20, "--steps", "-n", help="Number of steps"),
    weight: float = typer.Option(0.5, "--weight", "-w",
                                 help="VGGish weight (0-1)"),
    pool_k: int = typer.Option(75, "--pool-k", help="Adaptive pool size"),
    scale: str = typer.Option("2s", "--scale", "-s", help="Time scale"),
    mode: str = typer.Option("average", "--mode", help="Temporal mode"),
    sounds_root: str = typer.Option(".", "--root", "-r", help="Sounds root dir"),
):
    """Interpolate between two sounds via score fusion."""
    async def _run_interp():
        db = _make_db(sounds_root)
        await db.load(scales=[scale], modes=[mode])
        path = await db.interpolate(
            source_a=(file_a, time_a),
            source_b=(file_b, time_b),
            n_steps=steps,
            models=['vggish', 'mel'],
            weights=[weight, 1.0 - weight],
            pool_k=pool_k, scale=scale, mode=mode,
        )
        for r in path:
            typer.echo(
                f"  step={r['step']:2d}  "
                f"t={r['t']:.2f}  "
                f"score={r['score']:.4f}  "
                f"{r['file']}  "
                f"@{r['start']:.1f}-{r['end']:.1f}s"
            )

    _run(_run_interp())


@app.command()
def benchmark(
    sounds_root: str = typer.Option(".", "--root", "-r", help="Sounds root dir"),
    n_queries: int = typer.Option(100, help="Number of queries"),
    top_k: int = typer.Option(5, help="Results per query"),
):
    """Benchmark search performance across all loaded indexes."""
    import time as time_mod
    import numpy as np

    async def _run_bench():
        db = _make_db(sounds_root)
        await db.load()
        if not db.indexes:
            typer.echo("No indexes loaded — nothing to benchmark.")
            raise typer.Exit(1)

        for key, idx in db.indexes.items():
            typer.echo(f"\n{key}: {idx.n_vectors} vectors, {idx.dim}d")

            n_test = min(n_queries, idx.n_vectors)
            ids = np.random.choice(idx.n_vectors, n_test, replace=False)

            latencies = []
            for vid in ids:
                vec = idx.index.reconstruct(int(vid))
                t0 = time_mod.perf_counter()
                idx.index.search(vec.reshape(1, -1), top_k)
                latencies.append(time_mod.perf_counter() - t0)

            lat = np.array(latencies) * 1000
            typer.echo(
                f"  Latency: p50={np.median(lat):.2f}ms "
                f"p95={np.percentile(lat, 95):.2f}ms "
                f"mean={lat.mean():.2f}ms"
            )

    _run(_run_bench())


@app.command("random-query")
def random_query(
    top_k: int = typer.Option(8, "-k", help="Number of results"),
    model: str = typer.Option("vggish", "--model", "-m", help="Model"),
    scale: str = typer.Option("2s", "--scale", "-s", help="Time scale"),
    mode: str = typer.Option("average", "--mode", help="Temporal mode"),
    sounds_root: str = typer.Option(".", "--root", "-r", help="Sounds root dir"),
):
    """Pick a random entry and find similar sounds."""
    async def _run_random():
        db = _make_db(sounds_root)
        await db.load(models=[model], scales=[scale], modes=[mode])
        entries = await db.random(1, model=model, scale=scale, mode=mode)
        if not entries:
            typer.echo("Empty index.")
            raise typer.Exit(1)

        entry = entries[0]
        basename = Path(entry['file']).name
        typer.echo(f"Random pick: {basename} @{entry['start']:.1f}-{entry['end']:.1f}s")
        typer.echo(f"  full path: {entry['file']}")
        typer.echo()

        results = await db.search(
            entry['file'], entry['start'],
            model=model, scale=scale, mode=mode,
            max_results=top_k,
        )
        _print_results(results)

    _run(_run_random())


@app.command("list")
def list_files(
    model: str = typer.Option("vggish", "--model", "-m", help="Model"),
    scale: str = typer.Option("2s", "--scale", "-s", help="Time scale"),
    mode: str = typer.Option("average", "--mode", help="Temporal mode"),
    sounds_root: str = typer.Option(".", "--root", "-r", help="Sounds root dir"),
):
    """List all files in the database."""
    async def _run_list():
        db = _make_db(sounds_root)
        await db.load(models=[model], scales=[scale], modes=[mode])
        key = f"{model}_{scale}_{mode}"
        idx = db.indexes.get(key)
        if not idx or not idx.files:
            typer.echo("No files in index.")
            raise typer.Exit(1)
        for f in sorted(idx.files):
            typer.echo(f)
        typer.echo(f"\n{len(idx.files)} files, {idx.n_vectors} vectors")

    _run(_run_list())


@app.command("shuffle")
def shuffle(
    model: str = typer.Option("vggish", "--model", "-m", help="Model"),
    scale: str = typer.Option("2s", "--scale", "-s", help="Time scale"),
    mode: str = typer.Option("average", "--mode", help="Temporal mode"),
    sounds_root: str = typer.Option(".", "--root", "-r", help="Sounds root dir"),
):
    """Pick one random file+time segment from the database."""
    async def _run_shuffle():
        db = _make_db(sounds_root)
        await db.load(models=[model], scales=[scale], modes=[mode])
        entries = await db.random(1, model=model, scale=scale, mode=mode)
        if not entries:
            typer.echo("Empty index.")
            raise typer.Exit(1)
        e = entries[0]
        typer.echo(f"{e['file']}  @{e['start']:.1f}-{e['end']:.1f}s")

    _run(_run_shuffle())


@app.command("run-server")
def run_server(
    port: int = typer.Option(57140, help="OSC listen port"),
    reply_port: int = typer.Option(57120, help="OSC reply port"),
    sounds_root: str = typer.Option(".", "--root", "-r", help="Sounds root dir"),
):
    """Run the OSC server in the foreground."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    from .osc_api import run_server as _run_osc

    _run(_run_osc(
        port=port, reply_port=reply_port,
        sounds_root=sounds_root,
    ))


# --- Server subcommands (LaunchAgent management) ---


@server_app.command("start")
def server_start(
    name: str = typer.Option("audiodb", help="Instance name"),
    port: int = typer.Option(57140, help="OSC listen port"),
    reply_port: int = typer.Option(57120, help="OSC reply port"),
    sounds_root: str = typer.Option(".", "--root", "-r", help="Sounds root dir"),
):
    """Start a background server instance (LaunchAgent)."""
    from . import daemon
    result = daemon.start(
        name, port=port, reply_port=reply_port,
        sounds_root=sounds_root,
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


# --- Tidal subcommands ---


@tidal_app.command("compose")
def tidal_compose(
    config: str = typer.Argument(..., help="YAML config file"),
    output: Optional[str] = typer.Option(
        None, "-o", "--output", help="Score output path (default: <config>_score.yaml)"
    ),
    render_wav: Optional[str] = typer.Option(
        None, "--render", help="Also render to this WAV path after composing"
    ),
):
    """Compose a tidal score from a config file."""
    from .tidal.compose import load_config, compose, save_score

    async def _run_compose():
        cfg = load_config(config)
        score = await compose(cfg, config_path=config)
        out_path = output or Path(config).stem + "_score.yaml"
        save_score(score, out_path)

        if render_wav is not None:
            from .tidal.render import render
            await render(score, output_override=render_wav)

    _run(_run_compose())


@tidal_app.command("render")
def tidal_render(
    score: str = typer.Argument(..., help="Score YAML file"),
    output: Optional[str] = typer.Option(
        None, "-o", "--output", help="Output WAV path (overrides score)"
    ),
):
    """Render a tidal score to a WAV file."""
    from .tidal.render import load_score, render

    async def _run_render():
        s = load_score(score)
        await render(s, output_override=output)

    _run(_run_render())


# --- Helpers ---

def _print_results(results):
    """Pretty-print search results."""
    for i, r in enumerate(results):
        typer.echo(
            f"  {i:2d}  "
            f"score={r['score']:.4f}  "
            f"{r['file']}  "
            f"@{r['start']:.1f}-{r['end']:.1f}s"
        )
