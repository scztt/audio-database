"""Thin wrapper — real code lives in audiodb.tidal.render.

Usage:
    python tidal_render.py score.yaml [-o output.wav]
    audio-db tidal render score.yaml [-o output.wav]
"""

import argparse
import asyncio

from audiodb.tidal.render import load_score, render


def main():
    parser = argparse.ArgumentParser(description="Render a tidal score to WAV")
    parser.add_argument("score", help="Score YAML file")
    parser.add_argument("-o", "--output", help="Output WAV path (overrides score)")
    args = parser.parse_args()

    score = load_score(args.score)
    asyncio.run(render(score, output_override=args.output))


if __name__ == "__main__":
    main()
