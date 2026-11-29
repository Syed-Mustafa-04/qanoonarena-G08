"""Step 4, item 4: the dashboard comparing our four versions.

    python -m agent.dashboard --group G08 --split dev

Reads the run manifests and per-turn CSVs that harness.evaluate wrote (nothing is
recomputed by hand) and produces:

    report/dashboard.png    four panels: score, tokens per turn, latency, ungrounded rate
    report/dashboard.html   the same numbers as a table, plus the per-metric breakdown
    report/dashboard.json   the raw numbers behind both

The screenshot the assignment asks for is report/dashboard.png.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from harness.common import ROOT, load_config
from harness.metrics import aggregate

ORDER = ["M0+A0", "M1+A0", "M2+A0", "M3+A0", "M0+A1", "M1+A1", "M2+A1", "M3+A1",
         "M0+A2", "M1+A2", "M2+A2", "M3+A2"]
LABEL = {"M0+A0": "V1 baseline", "M2+A0": "V2 memory", "M0+A1": "V3 training", "M2+A1": "V4 both"}


def collect(group: str, split: str) -> dict:
    cfg = load_config()
    res_dir = ROOT / cfg["paths"]["results_dir"]
    by_config: dict = defaultdict(dict)
    for fp in sorted(res_dir.glob(f"{group}_*_{split}_s*.csv")):
        with open(fp, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if rows:
            by_config[rows[0]["config"]][int(rows[0]["seed"])] = rows
    if not by_config:
        raise SystemExit(f"No results for {group} on split '{split}'. Run harness.evaluate first.")

    base_tok = None
    if "M0+A0" in by_config:
        runs = by_config["M0+A0"].values()
        base_tok = sum(aggregate(r, cfg["scoring"]["weights"])["tokens_per_turn"] for r in runs) / len(runs)

    out = {}
    for config, seeds in by_config.items():
        aggs = [aggregate(rows, cfg["scoring"]["weights"], base_tok) for rows in seeds.values()]
        mean = {k: sum(a[k] for a in aggs) / len(aggs) for k in aggs[0] if isinstance(aggs[0][k], (int, float))}
        allrows = [r for rows in seeds.values() for r in rows]
        by_family = {}
        for fam in sorted({r["family"] for r in allrows if r["family"]}):
            fam_rows = [r for r in allrows if r["family"] == fam]
            by_family[fam] = round(sum(int(r["correct"]) for r in fam_rows) / len(fam_rows), 4)
        mem_rows = [r for r in allrows if r["memory_recall"] != ""]
        mean["accuracy_by_family"] = by_family
        mean["n_seeds"] = len(seeds)
        mean["seeds"] = sorted(seeds)
        mean["n_memory_turns"] = len(mem_rows)
        mean["mem_tokens_per_turn"] = round(
            sum(int(r["mem_tokens"]) for r in allrows) / max(1, len(allrows)), 1)
        mean["parse_fail_rate"] = round(
            1 - sum(int(r["parse_ok"]) for r in allrows) / max(1, len(allrows)), 4)
        out[config] = mean
    return {"group": group, "split": split, "baseline_tokens_per_turn": base_tok, "configs": out}


def make_png(data: dict, path: Path) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; skipping the PNG (pip install matplotlib)")
        return False

    configs = [c for c in ORDER if c in data["configs"]] or sorted(data["configs"])
    names = [LABEL.get(c, c) + "\n" + c for c in configs]
    g = lambda key: [data["configs"][c].get(key, 0) for c in configs]  # noqa: E731

    fig, ax = plt.subplots(2, 2, figsize=(12, 7.5))
    fig.suptitle(f"QanoonArena {data['group']} - four versions on '{data['split']}'", fontsize=13)

    bars = ax[0][0].bar(names, g("score"), color="#3b6ea5")
    ax[0][0].set_title("Composite score (0-100)")
    ax[0][0].set_ylim(0, max(g("score") + [1]) * 1.25)
    for b, v in zip(bars, g("score")):
        ax[0][0].text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
    if "M0+A0" in data["configs"]:
        ax[0][0].axhline(data["configs"]["M0+A0"]["score"], ls="--", c="grey", lw=1, label="baseline")
        ax[0][0].legend(fontsize=8)

    width = 0.2
    metrics = [("accuracy", "accuracy"), ("citation_f1", "citation F1"),
               ("abstain_f1", "abstain F1"), ("memory_recall", "memory recall")]
    for i, (key, lab) in enumerate(metrics):
        ax[0][1].bar([x + i * width for x in range(len(configs))], g(key), width, label=lab)
    ax[0][1].set_xticks([x + 1.5 * width for x in range(len(configs))])
    ax[0][1].set_xticklabels(names, fontsize=8)
    ax[0][1].set_title("Score components")
    ax[0][1].set_ylim(0, 1.05)
    ax[0][1].legend(fontsize=8, ncol=2)

    ax[1][0].bar(names, g("tokens_per_turn"), color="#8c6bb1")
    ax[1][0].set_title("Tokens per turn (cost)")
    for i, c in enumerate(configs):
        ax[1][0].text(i, data["configs"][c]["tokens_per_turn"],
                      f"{data['configs'][c]['tokens_per_turn']:.0f}", ha="center", va="bottom", fontsize=9)

    x = range(len(configs))
    ax[1][1].bar([i - 0.2 for i in x], [v / 1000 for v in g("latency_p50_ms")], 0.4, label="p50 (s)")
    ax[1][1].bar([i + 0.2 for i in x], [v / 1000 for v in g("latency_p95_ms")], 0.4, label="p95 (s)")
    ax2 = ax[1][1].twinx()
    ax2.plot(list(x), g("ungrounded_rate"), "o-", color="crimson", label="ungrounded rate")
    ax2.set_ylabel("ungrounded citation rate", color="crimson")
    ax2.set_ylim(0, max(g("ungrounded_rate") + [0.01]) * 1.3)
    ax[1][1].set_xticks(list(x))
    ax[1][1].set_xticklabels(names, fontsize=8)
    ax[1][1].set_title("Latency and ungrounded citations")
    ax[1][1].legend(fontsize=8, loc="upper left")

    for row in ax:
        for a in row:
            a.tick_params(labelsize=8)
            a.grid(axis="y", alpha=0.3)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=150)
    print("wrote", path)
    return True


def make_html(data: dict, path: Path) -> None:
    cols = ["score", "accuracy", "citation_f1", "abstain_f1", "memory_recall", "efficiency",
            "tokens_per_turn", "mem_tokens_per_turn", "latency_p50_ms", "latency_p95_ms",
            "ungrounded_rate", "parse_fail_rate", "n_turns", "n_seeds"]
    configs = [c for c in ORDER if c in data["configs"]] or sorted(data["configs"])
    fams = sorted({f for c in configs for f in data["configs"][c]["accuracy_by_family"]})

    def row(c):
        d = data["configs"][c]
        cells = "".join(f"<td>{d.get(k, ''):.4g}</td>" if isinstance(d.get(k), float)
                        else f"<td>{d.get(k, '')}</td>" for k in cols)
        fam = "".join(f"<td>{d['accuracy_by_family'].get(f, float('nan')):.0%}</td>" for f in fams)
        return f"<tr><th>{LABEL.get(c, '')} {c}</th>{cells}{fam}</tr>"

    head = "".join(f"<th>{c}</th>" for c in cols) + "".join(f"<th>{f} acc</th>" for f in fams)
    html = f"""<!doctype html><meta charset="utf-8"><title>QanoonArena {data['group']} dashboard</title>
<style>body{{font:14px system-ui,sans-serif;margin:2rem;color:#222}}
table{{border-collapse:collapse}}th,td{{border:1px solid #ccc;padding:4px 8px;text-align:right}}
th:first-child{{text-align:left;white-space:nowrap}}thead th{{background:#eef2f7}}
caption{{text-align:left;font-weight:600;padding-bottom:.5rem}}</style>
<h1>QanoonArena {data['group']} - split '{data['split']}'</h1>
<p>Generated from <code>results/</code>. Baseline tokens per turn:
{data['baseline_tokens_per_turn']:.1f}</p>
<img src="dashboard.png" style="max-width:100%">
<table><caption>Four versions, averaged over seeds</caption>
<thead><tr><th>version</th>{head}</tr></thead>
<tbody>{''.join(row(c) for c in configs)}</tbody></table>
"""
    path.write_text(html, encoding="utf-8")
    print("wrote", path)


def main(argv=None):
    p = argparse.ArgumentParser(description="Step 4 dashboard")
    p.add_argument("--group", required=True)
    p.add_argument("--split", default="dev")
    p.add_argument("--out", default="report")
    a = p.parse_args(argv)

    data = collect(a.group, a.split)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "dashboard.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    make_png(data, out / "dashboard.png")
    make_html(data, out / "dashboard.html")

    print(f"\n{'version':22}{'score':>8}{'acc':>7}{'citeF1':>8}{'absF1':>7}{'memRec':>8}"
          f"{'eff':>7}{'tok/turn':>10}{'ungr':>7}")
    for c in [c for c in ORDER if c in data["configs"]]:
        d = data["configs"][c]
        print(f"{LABEL.get(c, '') + ' ' + c:22}{d['score']:>8.2f}{d['accuracy']:>7.3f}"
              f"{d['citation_f1']:>8.3f}{d['abstain_f1']:>7.3f}{d['memory_recall']:>8.3f}"
              f"{d['efficiency']:>7.3f}{d['tokens_per_turn']:>10.0f}{d['ungrounded_rate']:>7.3f}")


if __name__ == "__main__":
    main()
