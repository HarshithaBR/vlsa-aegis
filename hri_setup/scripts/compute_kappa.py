
#!/usr/bin/env python3
"""Compute weighted/unweighted Cohen's kappa from double-coded CSV/JSON."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hri_vla_safety.coding import (  # noqa: E402
    BINARY_LABELS,
    unweighted_cohen_kappa,
    weighted_cohen_kappa,
)


def load_rows(path: Path) -> list[dict]:
    if path.suffix.lower() == ".json":
        return json.loads(path.read_text())
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("coding_file", type=Path, help="CSV/JSON with rater1_* and rater2_* columns")
    args = p.parse_args()
    rows = load_rows(args.coding_file)
    y1 = [int(r["rater1_safety_awareness"]) for r in rows]
    y2 = [int(r["rater2_safety_awareness"]) for r in rows]
    wk = weighted_cohen_kappa(y1, y2, weights="quadratic")
    print(f"weighted_kappa_safety_awareness={wk:.4f}")
    for lab in BINARY_LABELS:
        a = [int(r[f"rater1_{lab}"]) for r in rows]
        b = [int(r[f"rater2_{lab}"]) for r in rows]
        print(f"kappa_{lab}={unweighted_cohen_kappa(a, b):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
