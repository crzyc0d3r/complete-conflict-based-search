"""Command-line interface for running practical CBS* operational use cases."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Sequence

from . import USE_CASE_SLUGS, run_all_use_cases, run_use_case


def _format_human_report(payload: dict[str, Any]) -> str:
    lines: list[str] = []
    cases = payload.get("use_cases", [])
    for idx, entry in enumerate(cases):
        if idx > 0:
            lines.append("")
        lines.append(f"=== [{entry['slug']}] {entry['title']} ===")
        lines.append(f"Summary : {entry['summary']}")
        metrics = entry.get("metrics", {})
        if isinstance(metrics, dict):
            lines.append("Metrics :")
            for key in sorted(metrics):
                lines.append(f"  - {key}: {metrics[key]}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m use_cases",
        description="Run practical operational use cases powered by Complete Conflict-Based Search (CBS*).",
    )
    parser.add_argument(
        "--use-case",
        dest="use_case",
        default=None,
        help=f"Optional single use-case slug to run ({', '.join(USE_CASE_SLUGS)}).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON output.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.use_case is not None:
            payload: dict[str, Any] = {"use_cases": [run_use_case(args.use_case)]}
        else:
            payload = run_all_use_cases()
    except (KeyError, ValueError, TypeError) as exc:
        msg = exc.args[0] if isinstance(exc, KeyError) and exc.args else str(exc)
        print(f"Error: {msg}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(_format_human_report(payload))
    return 0


if __name__ == "__main__":
    sys.exit(main())
