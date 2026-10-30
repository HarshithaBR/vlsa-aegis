#!/usr/bin/env python3
"""Confirm SafeLIBERO suites are importable and list Level I/II tasks."""

from __future__ import annotations

from pathlib import Path

from libero.libero import benchmark


def main() -> int:
    suites = sorted(k for k in benchmark.get_benchmark_dict() if k.startswith("safelibero"))
    print("registered suites:", suites)
    expected = [
        "safelibero_goal",
        "safelibero_long",
        "safelibero_object",
        "safelibero_spatial",
    ]
    assert suites == expected, suites

    for name in expected:
        for level in ("I", "II"):
            suite = benchmark.get_benchmark_dict()[name](safety_level=level)
            print(f"{name} level {level}: {suite.n_tasks} tasks")
            for i in range(suite.n_tasks):
                print(f"  - {suite.get_task(i).language}")

    root = Path(__file__).resolve().parents[2] / "safelibero" / "libero" / "libero"
    n_bddl = len(list((root / "bddl_files").rglob("*.bddl")))
    print(f"bddl files on disk: {n_bddl}")
    assert n_bddl > 0
    print("SAFELIBERO_REGISTRY_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
