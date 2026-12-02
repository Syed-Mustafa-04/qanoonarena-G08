"""Merge the three reviewed worksheets into the submission ERRORS.csv.

    python scripts/build_errors_csv.py

Reads review_pack/ERRORS_review_part*.csv, keeps the rows marked KEEP=yes, validates the
FINAL_CODE on each, and writes ERRORS.csv in the seven-column format that
templates/ERRORS.csv defines. Refuses to write if fewer than 60 rows survive, because the
assignment requires 60 labelled turns (README.md:143).
"""
from __future__ import annotations

import collections
import csv
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
PACK = ROOT / "review_pack"
OUT = ROOT / "ERRORS.csv"
REQUIRED = 60
CODES = {f"E{i}" for i in range(1, 9)}
FIELDS = ["config", "seed", "session_id", "turn", "code", "secondary_code", "note"]


def main() -> int:
    parts = sorted(PACK.glob("ERRORS_review_part*.csv"))
    if not parts:
        sys.exit(f"No worksheets found in {PACK}")

    kept, problems, seen = [], [], set()
    for p in parts:
        n_file = 0
        for r in csv.DictReader(p.open(encoding="utf-8")):
            keep = (r.get("KEEP") or "").strip().lower()
            code = (r.get("FINAL_CODE") or "").strip().upper()
            if keep not in ("yes", "y", "true", "1"):
                if keep not in ("no", "n", "false", "0", ""):
                    problems.append(f"{p.name} row {r['n']}: KEEP={r['KEEP']!r} not understood")
                continue
            if code not in CODES:
                problems.append(f"{p.name} row {r['n']}: KEEP=yes but FINAL_CODE={code!r} invalid")
                continue
            key = (r["config"], r["seed"], r["session_id"], r["turn"])
            if key in seen:
                problems.append(f"{p.name} row {r['n']}: duplicate turn {key}")
                continue
            seen.add(key)
            note = (r.get("reviewer_comment") or r.get("evidence")
                    or r.get("drafter_note") or "").strip()
            kept.append({"config": r["config"], "seed": r["seed"],
                         "session_id": r["session_id"], "turn": r["turn"],
                         "code": code,
                         "secondary_code": (r.get("secondary") or "").strip().upper(),
                         "note": note[:300]})
            n_file += 1
        print(f"  {p.name}: {n_file} kept")

    if problems:
        print(f"\n{len(problems)} problem(s):")
        for m in problems[:20]:
            print("   -", m)
        if len(problems) > 20:
            print(f"   ... and {len(problems) - 20} more")

    print(f"\ntotal kept: {len(kept)} / {REQUIRED} required")
    if len(kept) < REQUIRED:
        sys.exit(f"REFUSING to write ERRORS.csv: {REQUIRED - len(kept)} more row(s) needed. "
                 "Mark more rows KEEP=yes and rerun.")

    kept.sort(key=lambda r: (r["config"], r["session_id"], int(r["turn"])))
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(kept)

    print(f"wrote {OUT.name} with {len(kept)} rows")
    by_code = collections.Counter(r["code"] for r in kept)
    print("by code:   ", "  ".join(f"E{i}={by_code.get(f'E{i}', 0)}" for i in range(1, 9)))
    print("by version:", dict(collections.Counter(r["config"] for r in kept)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
