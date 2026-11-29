"""Model-free retrieval probe for our memory (Group G08, Step 2 development tool).

Why this exists
---------------
The composite score needs a GPU and hours of generation. But the single thing our
memory is supposed to fix - getting the right document in front of the model when the
decisive fact was said several turns ago - can be measured with no model at all, in a
few seconds, on a laptop. This script replays every conversation through
memory.read -> BM25 -> memory.write and reports how often the gold citation appears in
the retrieved top-5. If M2 does not beat M0 here, no amount of fine-tuning will save us.

    python -m agent.probe                          # M0 vs M2 on dev
    python -m agent.probe --split smoke
    python -m agent.probe --memory M0 M2 --show 3  # also print example fact tables
    python -m agent.probe --misses 10              # list turns M2 still gets wrong

Nothing in harness/ is touched; the probe only reads it.
"""
from __future__ import annotations

import argparse
import os
from collections import defaultdict

from harness.answer import Answer
from harness.common import ROOT, Corpus, approx_tokens, load_config, read_jsonl
from harness.retriever import BM25Retriever

from .memory import get_memory

SPLITS = {"dev": "dev.jsonl", "smoke": "smoke.jsonl", "example": "example_sessions.jsonl",
          "train": "train.jsonl"}


def _base(doc_id: str) -> str:
    return doc_id.split("@")[0].split("#")[0]


def replay(memory_code: str, sessions: list, retriever: BM25Retriever, budget: int) -> dict:
    """Run every turn through read -> retrieve -> write and record retrieval quality."""
    mem = get_memory(memory_code)
    turns = []
    for sess in sessions:
        sid = sess["session_id"]
        mem.reset(sid)
        for ti, turn in enumerate(sess["turns"], 1):
            user = turn["user"]
            mr = mem.read(sid, user, budget, approx_tokens)
            query = (user + " " + (mr.retrieval_hint or "")).strip()
            hits = retriever.search(query)
            ranked = [_base(h.doc_id) for h in hits]
            gold = turn.get("gold") or {}
            gold_cites = [_base(c) for c in (gold.get("citations") or [])]
            if gold_cites:
                ranks = [ranked.index(g) + 1 for g in gold_cites if g in ranked]
                turns.append({
                    "session_id": sid, "turn": ti, "type": sess.get("type", ""),
                    "memory_dependent": bool(gold.get("memory_dependent")),
                    "gold": gold_cites, "retrieved": ranked,
                    "hit": len(ranks) == len(gold_cites) and bool(ranks),
                    "rank": min(ranks) if ranks else 0,
                    "mem_tokens": approx_tokens(mr.text),
                    "hint": mr.retrieval_hint or "",
                    "mem_doc_ids": list(mr.doc_ids),
                })
            # memory sees the reference answer, exactly as harness/build_sft_data.py does
            g = gold or {"answer": "Noted.", "citations": []}
            mem.write(sid, ti, user, Answer(g.get("answer", "Noted."), list(g.get("citations") or [])), {})
    return {"memory": memory_code, "turns": turns, "instance": mem}


def summarize(rows: list) -> dict:
    def block(rs):
        if not rs:
            return {"n": 0, "hit": 0.0, "mrr": 0.0}
        hit = sum(1 for r in rs if r["hit"]) / len(rs)
        mrr = sum((1.0 / r["rank"]) if r["rank"] else 0.0 for r in rs) / len(rs)
        return {"n": len(rs), "hit": hit, "mrr": mrr}

    out = {"all": block(rows), "memdep": block([r for r in rows if r["memory_dependent"]]),
           "plain": block([r for r in rows if not r["memory_dependent"]])}
    by_type = defaultdict(list)
    for r in rows:
        by_type[r["type"]].append(r)
    out["by_type"] = {t: block(rs) for t, rs in sorted(by_type.items())}
    out["mem_tokens"] = (sum(r["mem_tokens"] for r in rows) / len(rows)) if rows else 0.0
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--split", default="dev", choices=sorted(SPLITS))
    p.add_argument("--file", default=None, help="a JSONL question file instead of a split "
                                                "(contrib/G08.jsonl, the secret test, ...)")
    p.add_argument("--memory", nargs="+", default=["M0", "M2"])
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--show", type=int, default=0, help="print the fact table of N sessions")
    p.add_argument("--misses", type=int, default=0, help="print N turns the last memory still misses")
    a = p.parse_args(argv)

    cfg = load_config()
    budget = cfg["context"]["memory_budget_tokens"]
    source = a.file or (ROOT / cfg["paths"]["data_dir"] / SPLITS[a.split])
    sessions = read_jsonl(source)
    if a.limit:
        sessions = sessions[: a.limit]
    retriever = BM25Retriever(Corpus(), cfg)

    a.split = a.file or a.split
    print(f"split={a.split}  sessions={len(sessions)}  "
          f"turns={sum(len(s['turns']) for s in sessions)}  memory_budget={budget}")
    env = {k: v for k, v in os.environ.items() if k.startswith("QA_M2_")}
    if env:
        print("M2 settings from the environment:", env)
    print()

    results = {}
    for code in a.memory:
        res = replay(code, sessions, retriever, budget)
        results[code] = (res, summarize(res["turns"]))

    head = f"{'memory':8} {'gold in top-5':>14} {'MRR':>7} {'memory-dependent':>18} {'other':>8} {'mem tok/turn':>13}"
    print(head)
    print("-" * len(head))
    for code in a.memory:
        _, s = results[code]
        print(f"{code:8} {s['all']['hit']:>13.1%} {s['all']['mrr']:>7.3f} "
              f"{s['memdep']['hit']:>17.1%} {s['plain']['hit']:>7.1%} {s['mem_tokens']:>13.1f}")

    print("\nby question type (gold citation in top-5)")
    types = sorted({t for code in a.memory for t in results[code][1]["by_type"]})
    print(f"{'memory':8}" + "".join(f"{t:>10}" for t in types))
    for code in a.memory:
        _, s = results[code]
        row = "".join(f"{s['by_type'].get(t, {'hit': 0})['hit']:>9.0%} " for t in types)
        print(f"{code:8}{row}")

    if len(a.memory) == 2:
        base, new = a.memory
        b = {(r["session_id"], r["turn"]): r for r in results[base][0]["turns"]}
        n = {(r["session_id"], r["turn"]): r for r in results[new][0]["turns"]}
        fixed = [k for k in n if not b.get(k, {}).get("hit") and n[k]["hit"]]
        broke = [k for k in n if b.get(k, {}).get("hit") and not n[k]["hit"]]
        print(f"\n{new} vs {base}: fixed {len(fixed)} turns, broke {len(broke)} turns")
        for k in broke[:10]:
            print(f"  BROKE {k[0]} turn {k[1]}  gold={n[k]['gold']}  hint='{n[k]['hint'][:70]}'")

    last = a.memory[-1]
    if a.misses:
        print(f"\nturns {last} still misses:")
        for r in [r for r in results[last][0]["turns"] if not r["hit"]][: a.misses]:
            print(f"  {r['session_id']} turn {r['turn']} [{r['type']}] gold={r['gold']}")
            print(f"      hint : {r['hint'][:110]}")
            print(f"      top-5: {r['retrieved']}")

    if a.show:
        mem = results[last][0]["instance"]
        print(f"\nfact tables held by {last} at the end of {a.show} session(s):")
        for sess in sessions[: a.show]:
            sid = sess["session_id"]
            print(f"\n  {sid} ({sess.get('type')})")
            for f in getattr(mem, "facts", {}).get(sid, []):
                mark = f"  SUPERSEDED at turn {f['superseded_by']}" if f.get("superseded_by") else ""
                doc = f"  [{f['doc_id']}]" if f.get("doc_id") else ""
                print(f"    t{f['turn']:>2} {f['type']:<12} {f['value'][:72]}{doc}{mark}")


if __name__ == "__main__":
    main()
