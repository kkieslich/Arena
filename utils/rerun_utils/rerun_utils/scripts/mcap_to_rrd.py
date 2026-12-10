#! /usr/bin/env python3
"""CLI entry point converting an Arena `.mcap` episode (or `episode_NNN` directory) into a cached Rerun `.rrd`."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from rerun_utils.mcap_replay import ensure_episode_rrd


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Convert an Arena .mcap episode into a Rerun .rrd recording.")
    parser.add_argument("episode_path", help="Path to an episode_NNN directory or a direct .mcap file.")
    parser.add_argument("--out", default=None, help="Output .rrd file path (default: <episode>.rrd next to .mcap).")
    parser.add_argument("--force", action="store_true", help="Rebuild the .rrd even when a valid cached file exists.")
    parser.add_argument("--max-rate-hz", type=float, default=20.0, help="Rate cap per topic and TF frame in Hz (0 = uncapped).")
    parser.add_argument("--progress", action="store_true", help="Print `progress <fraction>` lines while converting, before the .rrd path.")
    return parser


def _print_progress(fraction: float) -> None:
    print(f"progress {fraction:.4f}", flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out = ensure_episode_rrd(
        args.episode_path,
        out_path=args.out,
        force=bool(args.force),
        max_rate_hz=float(args.max_rate_hz),
        progress=_print_progress if args.progress else None,
    )
    print(out, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
