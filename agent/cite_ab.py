"""Step 4, item 2: choose the citation policy from evidence, without spending GPU time.

    python -m agent.cite_ab --group G08 --split dev --config M2+A0

The citation checker is pure post-processing: given the model's raw output and the ids it
was shown, every policy is a deterministic function. So instead of generating the dev set
four times, we take the RAW answer that the `generate` span of each trace recorded
(before cite_check touched it), replay all five policies over it, and re-score.

That makes the comparison exactly controlled - every policy sees the identical
generations, so any difference is the policy and nothing else - and it costs nothing.

Writes report/cite_policy_ab.json and prints the table that goes in the report.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from harness.answer import parse_answer
from harness.common import ROOT, Corpus, load_config, read_jsonl
from harness.metrics import aggregate, score_turn

from . import cite_check

POLICIES = ["none", "flag", "invalid", "drop", "block"]
SPLIT_FILES = {"dev": "dev.jsonl", "smoke": "smoke.jsonl", "example": "example_sessions.jsonl"}


def load_raw_answers(group: str, split: str, config: str) -> dict:
    """(session_id, turn) -> the answer exactly as the model produced it."""
    cfg = load_config()
    out: dict = {}
    pattern = f"{group}_{config}_{split}_s*.jsonl"
    for fp in sorted((ROOT / cfg["paths"]["traces_dir"]).glob(pattern)):
        by_trace = defaultdict(list)
        for line in fp.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.strip():
                s = json.loads(line)
                by_trace[s["trace_id"]].append(s)
        for spans in by_trace.values():
            root = next((s for s in spans if s["name"] == "turn"), None)
            gen = next((s for s in spans if s["name"] == "generate"), None)
            if not root or not gen:
                continue
            raw = gen["attributes"].get("raw_output")
            if not raw:
                continue
            a = root["attributes"]
            out[(a["session_id"], a["turn"])] = {
                "answer": parse_answer(raw),
                "tokens_in": a.get("tokens_in", 0), "tokens_out": a.get("tokens_out", 0),
                "latency_ms": a.get("latency_ms", 0), "mem_tokens": a.get("mem_tokens", 0),
                "seed": a.get("seed"), "config": a.get("config"),
            }
    return out


def load_allowed(group: str, split: str, config: str) -> dict:
    cfg = load_config()
    out: dict = {}
    for fp in sorted((ROOT / cfg["paths"]["results_dir"]).glob(f"{group}_{config}_{split}_s*.pred.jsonl")):
        for line in fp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                p = json.loads(line)
                out[(p["session_id"], p["turn"])] = set(p.get("allowed_ids") or [])
    return out


def load_gold(split: str, questions: str | None) -> dict:
    cfg = load_config()
    path = questions or (ROOT / cfg["paths"]["data_dir"] / SPLIT_FILES.get(split, f"{split}.jsonl"))
    out: dict = {}
    for s in read_jsonl(path):
        for ti, t in enumerate(s["turns"], 1):
            if t.get("gold"):
                out[(s["session_id"], ti)] = (t["gold"], s.get("type", ""))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description="Compare citation policies on stored answers")
    p.add_argument("--group", required=True)
    p.add_argument("--split", default="dev")
    p.add_argument("--config", default="M2+A0", help="which version's traces to replay")
    p.add_argument("--questions", default=None)
    p.add_argument("--out", default="report/cite_policy_ab.json")
    a = p.parse_args(argv)

    cfg = load_config()
    corpus = Corpus()
    raws = load_raw_answers(a.group, a.split, a.config)
    allowed = load_allowed(a.group, a.split, a.config)
    gold = load_gold(a.split, a.questions)
    keys = [k for k in raws if k in gold and k in allowed]
    if not keys:
        raise SystemExit(
            f"Nothing to replay for {a.group} {a.config} on '{a.split}'.\n"
            "Needs both traces/ (for the raw model output) and results/*.pred.jsonl "
            "(for the ids the model was shown). Run harness.evaluate first."
        )

    base_tok = None
    base_fp = sorted((ROOT / cfg["paths"]["results_dir"]).glob(f"{a.group}_M0+A0_{a.split}_s*.json"))
    if base_fp:
        base_tok = json.loads(base_fp[0].read_text())["summary"].get("tokens_per_turn")

    table, detail = {}, {}
    for policy in POLICIES:
        rows, changed, blocked, dropped = [], 0, 0, 0
        for k in keys:
            rec, g = raws[k], gold[k][0]
            ans, flags = cite_check.check(rec["answer"], allowed[k], corpus, policy=policy)
            if flags["dropped"]:
                dropped += len(flags["dropped"])
            if flags["blocked"]:
                blocked += 1
            if ans.citations != rec["answer"].citations or ans.abstain != rec["answer"].abstain:
                changed += 1
            sc = score_turn(ans, g, corpus, allowed[k])
            rows.append({**sc, "tokens_in": rec["tokens_in"], "tokens_out": rec["tokens_out"],
                         "latency_ms": rec["latency_ms"], "family": gold[k][1]})
        agg = aggregate(rows, cfg["scoring"]["weights"], base_tok)
        table[policy] = agg
        detail[policy] = {"turns_changed": changed, "citations_dropped": dropped,
                          "answers_blocked": blocked}

    print(f"replayed {len(keys)} scored turns from {a.group} {a.config} on '{a.split}'\n")
    header = (f"{'policy':9}{'score':>8}{'cite_F1':>9}{'accuracy':>10}{'abstain_F1':>12}"
              f"{'ungrounded':>12}{'changed':>9}{'dropped':>9}{'blocked':>9}")
    print(header)
    print("-" * len(header))
    for policy in POLICIES:
        s, d = table[policy], detail[policy]
        print(f"{policy:9}{s['score']:>8.2f}{s['citation_f1']:>9.4f}{s['accuracy']:>10.4f}"
              f"{s['abstain_f1']:>12.4f}{s['ungrounded_rate']:>12.4f}"
              f"{d['turns_changed']:>9}{d['citations_dropped']:>9}{d['answers_blocked']:>9}")

    best = max(POLICIES, key=lambda p: table[p]["score"])
    print(f"\nbest by composite score: '{best}' "
          f"({table[best]['score']:.2f} vs {table['none']['score']:.2f} for no policy, "
          f"{table[best]['score'] - table['none']['score']:+.2f})")
    print("Set QA_CITE_POLICY, or change the default in agent/cite_check.py, "
          "and report this table.")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"group": a.group, "split": a.split, "config": a.config,
                               "n_turns": len(keys), "best": best,
                               "summary": table, "detail": detail}, indent=2), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
