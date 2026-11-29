"""Step 4, item 5: a first pass over the failed turns, to be checked by hand.

    python -m agent.errors_draft --group G08 --split dev --out ERRORS_draft.csv --limit 90

For every turn the evaluator scored wrong, this joins three sources - the results CSV,
the .pred.jsonl answers, and the trace spans - and proposes one error code from Section 9
of the assignment, with the evidence that led to it in the note column.

    E1  did not find the right document        gold citation never reached the model
    E2  wrong amendment / old version of law   amendment-history question, right section, wrong year
    E3  forgot a fact from an earlier message  memory-dependent turn, fact never reached memory
    E4  used a wrong or outdated fact          memory carried a value the user had corrected
    E5  cited a section that does not exist    or that nothing this turn supports
    E6  answered when it should have abstained
    E7  abstained when it could have answered
    E8  answer in the wrong format             JSON did not parse

IMPORTANT: this file is a DRAFT, not the submission. The rules below are heuristics and
they will be wrong on some rows. Read each row against its trace, correct the code, and
keep 60 verified rows as ERRORS.csv. The viva will ask about individual rows.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from harness.common import ROOT, load_config

COLUMNS = ["config", "seed", "session_id", "turn", "code", "secondary_code", "note"]


def _load_traces(group: str, split: str) -> dict:
    """(config, seed, session_id, turn) -> merged span attributes."""
    cfg = load_config()
    out: dict = {}
    for fp in sorted((ROOT / cfg["paths"]["traces_dir"]).glob(f"{group}_*_{split}_s*.jsonl")):
        by_trace = defaultdict(list)
        for line in fp.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.strip():
                s = json.loads(line)
                by_trace[s["trace_id"]].append(s)
        for spans in by_trace.values():
            root = next((s for s in spans if s["name"] == "turn"), None)
            if not root:
                continue
            a = root["attributes"]
            key = (a.get("config"), a.get("seed"), a.get("session_id"), a.get("turn"))
            merged = {"turn_attrs": a}
            for s in spans:
                if s["name"] != "turn":
                    merged[s["name"]] = s["attributes"]
            out[key] = merged
    return out


def _load_preds(group: str, split: str) -> dict:
    cfg = load_config()
    out: dict = {}
    for fp in sorted((ROOT / cfg["paths"]["results_dir"]).glob(f"{group}_*_{split}_s*.pred.jsonl")):
        parts = fp.name[:-len(".pred.jsonl")].split("_")
        config, seed = parts[1], int(parts[-1][1:])
        for line in fp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                p = json.loads(line)
                out[(config, seed, p["session_id"], p["turn"])] = p
    return out


def _gold(split: str) -> dict:
    cfg = load_config()
    files = {"dev": "dev.jsonl", "smoke": "smoke.jsonl", "example": "example_sessions.jsonl"}
    path = ROOT / cfg["paths"]["data_dir"] / files.get(split, f"{split}.jsonl")
    out: dict = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            s = json.loads(line)
            for ti, t in enumerate(s["turns"], 1):
                if t.get("gold"):
                    out[(s["session_id"], ti)] = {**t["gold"], "family": s.get("type", ""), "user": t["user"]}
    return out


def classify(row: dict, gold: dict, pred: dict, trace: dict) -> tuple:
    """Return (code, secondary_code, note). Heuristic - a human verifies every row."""
    notes = []
    sec = ""
    base = lambda ids: {str(i).split("@")[0] for i in (ids or [])}  # noqa: E731

    gold_cites = base(gold.get("citations"))
    retrieved = base(pred.get("retrieved"))
    allowed = base(pred.get("allowed_ids"))
    answer = (pred.get("answer") or {})
    cited = base(answer.get("citations"))
    flags = (trace.get("cite_check") or {})
    mem_items = (trace.get("memory_read") or {}).get("items") or []

    notes.append(f"gold={sorted(gold_cites) or '-'} cited={sorted(cited) or '-'} "
                 f"retrieved={sorted(retrieved) or '-'}")

    if not int(row["parse_ok"]):
        return "E8", "", "; ".join(notes + ["model output was not valid JSON"])

    if int(row["abstain_expected"]) and not int(row["abstained"]):
        return "E6", "", "; ".join(notes + ["gold expects 'I am not sure', the bot answered"])

    if not int(row["abstain_expected"]) and int(row["abstained"]):
        sec = "E1" if gold_cites and not (gold_cites & retrieved) else ""
        notes.append("bot abstained although the question is answerable")
        if sec:
            notes.append("the gold document was never retrieved, so abstaining was "
                         "reasonable given what it saw")
        return "E7", sec, "; ".join(notes)

    invalid = flags.get("invalid_ids") or []
    if invalid:
        notes.append(f"cited ids that do not exist in the corpus: {invalid}")
        return "E5", "", "; ".join(notes)

    # Memory-dependent turns are judged FIRST. On those turns "the gold document was not
    # retrieved" (E1) is the symptom; the cause we are asked to record is that the earlier
    # fact never reached the query (E3) or that a stale one did (E4).
    if row["memory_recall"] != "":
        superseded = [i for i in mem_items if i.get("superseded_by")]
        stale = [i for i in mem_items if i.get("replaces")]
        if gold_cites and not (gold_cites & retrieved):
            notes.append(f"memory-dependent; memory read {len(mem_items)} item(s); "
                         f"the gold document never reached the model")
            if superseded:
                notes.append(f"a superseded value was still visible: "
                             f"{[i.get('value') for i in superseded][:2]}")
                return "E4", "E1", "; ".join(notes)
            return "E3", "E1", "; ".join(notes)
        if cited and gold_cites and not (cited & gold_cites):
            notes.append("memory-dependent; the gold document WAS retrieved, "
                         "but a different section was cited")
            return "E5", "E3", "; ".join(notes)
        notes.append(f"memory-dependent; right document and citation, but the answer missed "
                     f"{gold.get('answer_keywords')}; memory held {len(mem_items)} item(s), "
                     f"{len(stale)} of them corrections")
        return ("E4" if superseded else "E3"), "", "; ".join(notes)

    if cited and gold_cites and not (cited & gold_cites):
        if not (gold_cites & retrieved):
            notes.append("the gold document was never in the retrieved set")
            return "E1", "E5", "; ".join(notes)
        notes.append("the gold document WAS retrieved but a different section was cited")
        return "E5", "", "; ".join(notes)

    if gold_cites and not (gold_cites & retrieved):
        notes.append("the gold document was never in the retrieved set")
        return "E1", "", "; ".join(notes)

    if gold.get("family") == "T4":
        notes.append("amendment-history question, right section cited, keywords "
                     f"{gold.get('answer_keywords')} not all present -> wrong amendment or year")
        return "E2", "", "; ".join(notes)

    # Right document, right citation, wrong content. The code list has no bucket for this,
    # so we record it as E5 (the citation does not support the answer given) and say so.
    notes.append(f"right document and citation, but the answer missed {gold.get('answer_keywords')}; "
                 "CHECK BY HAND: content error, so the cited section does not support this answer")
    return "E5", "", "; ".join(notes)


def main(argv=None):
    p = argparse.ArgumentParser(description="Draft ERRORS.csv from the results and traces")
    p.add_argument("--group", required=True)
    p.add_argument("--split", default="dev")
    p.add_argument("--out", default="ERRORS_draft.csv")
    p.add_argument("--limit", type=int, default=90, help="how many failed turns to draft")
    a = p.parse_args(argv)

    cfg = load_config()
    traces, preds, gold = _load_traces(a.group, a.split), _load_preds(a.group, a.split), _gold(a.split)

    failed = []
    for fp in sorted((ROOT / cfg["paths"]["results_dir"]).glob(f"{a.group}_*_{a.split}_s*.csv")):
        with open(fp, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if not int(row["correct"]):
                    failed.append(row)
    if not failed:
        raise SystemExit(f"No failed turns found for {a.group} on '{a.split}'. "
                         "Either nothing has been run, or every turn was correct.")

    # spread the draft over the four versions rather than taking one run's failures only
    by_config = defaultdict(list)
    for r in failed:
        by_config[r["config"]].append(r)
    picked, i = [], 0
    while len(picked) < min(a.limit, len(failed)):
        added = False
        for config in sorted(by_config):
            if i < len(by_config[config]):
                picked.append(by_config[config][i])
                added = True
                if len(picked) >= a.limit:
                    break
        if not added:
            break
        i += 1

    rows, counts = [], defaultdict(int)
    for r in picked:
        key = (r["config"], int(r["seed"]), r["session_id"], int(r["turn"]))
        code, sec, note = classify(r, gold.get((r["session_id"], int(r["turn"])), {}),
                                   preds.get(key, {}), traces.get(key, {}))
        counts[code] += 1
        rows.append({"config": r["config"], "seed": r["seed"], "session_id": r["session_id"],
                     "turn": r["turn"], "code": code, "secondary_code": sec, "note": note})

    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)

    print(f"{len(failed)} failed turns in total; drafted {len(rows)} into {a.out}")
    print("proposed codes:", dict(sorted(counts.items())))
    print(f"\nby version: { {c: len(v) for c, v in sorted(by_config.items())} }")
    print("\nNEXT: open the file, check each row against its trace, fix wrong codes,")
    print("and keep 60 verified rows as ERRORS.csv.")


if __name__ == "__main__":
    main()
