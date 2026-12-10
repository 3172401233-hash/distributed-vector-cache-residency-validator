#!/usr/bin/env python3
"""Root-friendly acceptance entry point with common CI arguments."""

from __future__ import annotations

import argparse
import sys

from vector_residency_validator.acceptance import run_acceptance


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run vector residency acceptance gates.")
    parser.add_argument("--quick", action="store_true", help="Use smaller stress/benchmark profiles")
    parser.add_argument("--profile", choices=("fast", "standard"), default=None)
    parser.add_argument(
        "--output",
        "--report-path",
        dest="report_path",
        default=None,
        help="Write the JSON report to this path",
    )
    parser.add_argument("--strict", action="store_true", help="Fail on any gate failure (default behavior)")
    parser.add_argument("--no-write-report", action="store_true")
    args = parser.parse_args(argv)

    report = run_acceptance(
        quick=args.quick,
        profile=args.profile,
        write_report=not args.no_write_report,
        report_path=args.report_path,
    )
    for name, value in report["gates"].items():
        print(f"  {name}: {value}")
    print(f"overall: {'PASS' if report['passed'] else 'FAIL'}")
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
