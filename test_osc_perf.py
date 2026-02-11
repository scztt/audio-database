"""Test OSC server performance: send queries and measure round-trip latency."""
import asyncio
import time
import numpy as np
from pythonosc.udp_client import SimpleUDPClient
from pythonosc.dispatcher import Dispatcher
from pythonosc.osc_server import AsyncIOOSCUDPServer


async def main():
    results = {}
    done_event = asyncio.Event()
    current_tag = None
    result_count = 0

    def on_result(addr, *args):
        nonlocal result_count
        result_count += 1

    def on_result_done(addr, *args):
        nonlocal result_count
        if current_tag:
            elapsed = (time.time() - results[current_tag]['t0']) * 1000
            results[current_tag]['latency_ms'] = elapsed
            results[current_tag]['n_results'] = result_count
        result_count = 0
        done_event.set()

    def on_stats_reply(addr, *args):
        if current_tag:
            elapsed = (time.time() - results[current_tag]['t0']) * 1000
            results[current_tag]['latency_ms'] = elapsed
            results[current_tag]['stats'] = args
        done_event.set()

    def on_error(addr, *args):
        if current_tag:
            elapsed = (time.time() - results[current_tag]['t0']) * 1000
            results[current_tag]['latency_ms'] = elapsed
            results[current_tag]['error'] = str(args)
        done_event.set()

    # Set up listener
    dispatcher = Dispatcher()
    dispatcher.map("/result", on_result)
    dispatcher.map("/result/done", on_result_done)
    dispatcher.map("/stats/reply", on_stats_reply)
    dispatcher.map("/error", on_error)

    loop = asyncio.get_event_loop()
    server = AsyncIOOSCUDPServer(
        ('0.0.0.0', 57121), dispatcher, loop,
    )
    transport, protocol = await server.create_serve_endpoint()

    client = SimpleUDPClient('127.0.0.1', 57140)

    async def timed_query(tag, msg, args):
        nonlocal current_tag
        done_event.clear()
        current_tag = tag
        results[tag] = {'t0': time.time()}
        client.send_message(msg, args)
        await asyncio.wait_for(done_event.wait(), timeout=5.0)

    # --- Tests ---
    print("=== OSC Server Performance Test ===\n")

    # 1. /stats
    await timed_query('stats', '/stats', [])
    print(f"/stats: {results['stats']['latency_ms']:.2f}ms")
    print(f"  -> {results['stats'].get('stats', 'N/A')}")

    # 2. /query/by_index (single)
    await timed_query('by_index_single', '/query/by_index', [42, 10])
    print(f"\n/query/by_index (single, top-10): {results['by_index_single']['latency_ms']:.2f}ms")
    print(f"  -> {results['by_index_single']['n_results']} results")

    # 3. /query/by_index repeated for latency stats
    latencies = []
    for i in range(50):
        idx = np.random.randint(0, 203)
        await timed_query(f'by_index_{i}', '/query/by_index', [int(idx), 10])
        latencies.append(results[f'by_index_{i}']['latency_ms'])
    latencies.sort()
    print(f"\n/query/by_index (50 queries, top-10):")
    print(f"  p50:  {latencies[25]:.2f}ms")
    print(f"  p95:  {latencies[47]:.2f}ms")
    print(f"  mean: {np.mean(latencies):.2f}ms")
    print(f"  min:  {min(latencies):.2f}ms")
    print(f"  max:  {max(latencies):.2f}ms")

    # 4. /query/by_file
    test_file = "/Volumes/chrys-rescue/_final/_sounds/SystemShock/Hits/BRKGLASS.WAV"
    await timed_query('by_file', '/query/by_file', [test_file, 0.0, 10, 1])
    print(f"\n/query/by_file (top-10, skip_same): {results['by_file']['latency_ms']:.2f}ms")
    print(f"  -> {results['by_file']['n_results']} results")

    # 5. /query/by_file repeated
    latencies_file = []
    for i in range(20):
        await timed_query(f'by_file_{i}', '/query/by_file', [test_file, 0.0, 10, 1])
        latencies_file.append(results[f'by_file_{i}']['latency_ms'])
    latencies_file.sort()
    print(f"\n/query/by_file (20 queries):")
    print(f"  p50:  {latencies_file[10]:.2f}ms")
    print(f"  p95:  {latencies_file[19]:.2f}ms")
    print(f"  mean: {np.mean(latencies_file):.2f}ms")

    # 6. /query/by_vector
    vec = np.random.randn(128).astype(np.float32)
    vec = vec / np.linalg.norm(vec)
    await timed_query('by_vector', '/query/by_vector', vec.tolist() + [10])
    print(f"\n/query/by_vector (128 floats + top_k): {results['by_vector']['latency_ms']:.2f}ms")
    print(f"  -> {results['by_vector']['n_results']} results")

    # 7. /query/random
    await timed_query('random', '/query/random', [10])
    print(f"\n/query/random (10): {results['random']['latency_ms']:.2f}ms")
    print(f"  -> {results['random']['n_results']} results")

    transport.close()
    print("\n=== Done ===")


if __name__ == '__main__':
    asyncio.run(main())
