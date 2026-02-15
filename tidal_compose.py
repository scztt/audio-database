"""Thin wrapper — real code lives in audiodb.tidal.compose.

Usage:
    python tidal_compose.py config.yaml [-o score.yaml]
    audio-db tidal compose config.yaml [-o score.yaml]
"""

import argparse
import asyncio
from pathlib import Path

from audiodb.tidal.compose import load_config, compose, save_score


def main():
    parser = argparse.ArgumentParser(description="Compose a tidal score from config")
    parser.add_argument("config", help="YAML config file")
    parser.add_argument(
        "-o", "--output", help="Score output path (default: <config_stem>_score.yaml)"
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    score = asyncio.run(compose(cfg, config_path=args.config))

    out_path = args.output or Path(args.config).stem + "_score.yaml"
    save_score(score, out_path)


if __name__ == "__main__":
    main()
