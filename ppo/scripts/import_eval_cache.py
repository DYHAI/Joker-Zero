"""Import existing evaluation matrix reports into the reusable evaluation cache."""

from __future__ import annotations

import argparse
from pathlib import Path

from prnt.eval_cache import EvalCache, import_matrix_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--cache-dir", type=Path, default=Path("eval-cache"))
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=Path.cwd(),
        help="Resolve relative checkpoint paths from this directory.",
    )
    args = parser.parse_args()

    cache = EvalCache(args.cache_dir)
    total_imported = 0
    for report in args.reports:
        imported, skipped = import_matrix_report(cache, report, base_dir=args.base_dir)
        total_imported += imported
        print(
            f"{report}: imported={imported} missing_checkpoints={skipped}",
            flush=True,
        )
    print(
        f"Evaluation cache now contains {total_imported} imported cells at {cache.root}",
        flush=True,
    )


if __name__ == "__main__":
    main()
