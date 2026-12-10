"""Command-line entry points for the vector residency validator."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from .acceptance import run_acceptance
from .benchmark import benchmark_slo
from .scenario import run_campaign


def _print_gates(report: dict) -> None:
    print("Distributed vector cache residency validator")
    for name, value in report["gates"].items():
        print(f"  {name}: {value}")
    print(f"overall: {'PASS' if report['passed'] else 'FAIL'}")
    print(f"report: {Path('artifacts/vector-residency-report.json').resolve()}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m vector_residency_validator",
        description="Validate generation-pinned vector segments, tombstones and replica convergence.",
    )
    subparsers = parser.add_subparsers(dest="command", required=False)

    acceptance = subparsers.add_parser("acceptance", help="Run full acceptance gates and write JSON report")
    acceptance.add_argument("--quick", action="store_true", help="Use smaller stress and benchmark profiles")
    acceptance.add_argument("--profile", choices=("fast", "standard"), default=None)
    acceptance.add_argument("--report-path", default=None)
    acceptance.add_argument("--no-write-report", action="store_true")

    check = subparsers.add_parser("check", help="Alias for acceptance --quick")
    check.add_argument("--quick", action="store_true", help="Accepted for compatibility; check is always quick")
    check.add_argument("--profile", choices=("fast", "standard"), default="fast")
    check.add_argument("--report-path", default=None)

    benchmark = subparsers.add_parser("benchmark", help="Run paired throughput/P99 benchmark")
    benchmark.add_argument("--profile", choices=("fast", "standard"), default="fast")
    benchmark.add_argument("--output", default=None)

    campaign = subparsers.add_parser("campaign", help="Run one deterministic chaos campaign")
    campaign.add_argument("--seed", type=int, default=7)
    campaign.add_argument("--quick", action="store_true")
    campaign.add_argument("--output", default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    command = args.command or "acceptance"

    if command == "benchmark":
        result = benchmark_slo(profile=args.profile)
        payload = result.to_dict()
        text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
        if args.output:
            path = Path(args.output)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        print(text)
        return 0 if result.passed else 2

    if command == "campaign":
        report = run_campaign(seed=args.seed, quick=args.quick)
        text = json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n"
        if args.output:
            path = Path(args.output)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        print(
            f"campaign seed={report['seed']} passed={report['passed']} "
            f"convergence_ms={report['convergence_max_elapsed_ms']} "
            f"violations={len(report['violations'])}"
        )
        if report["violations"]:
            print("\n".join(report["violations"]))
        return 0 if report["passed"] else 2

    if command == "check":
        report = run_acceptance(
            quick=True,
            profile=args.profile,
            write_report=True,
            report_path=args.report_path,
        )
        _print_gates(report)
        return 0 if report["passed"] else 2

    report = run_acceptance(
        quick=args.quick,
        profile=args.profile,
        write_report=not args.no_write_report,
        report_path=args.report_path,
    )
    _print_gates(report)
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
