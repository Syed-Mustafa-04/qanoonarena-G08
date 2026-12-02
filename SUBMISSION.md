# G08 — submission index

**AI-4016 Agentic AI, Assignment 3: QanoonArena**
Talha Qamar (i230013) · Hassan Abid (i230064) · Syed Mustafa (i230661)

Lottery draw: **M2 (fact memory) + A1 (QLoRA SFT)**. The four versions are
V1 `M0+A0`, V2 `M2+A0`, V3 `M0+A1`, V4 `M2+A1`.

## Links submitted separately

| | |
| --- | --- |
| Repository | <https://github.com/Syed-Mustafa-04/qanoonarena-G08> |
| Adapter (`adapters/a1`, 141 MB) | <https://drive.google.com/drive/folders/1hxWW5Qh87wjlK9HCaAl2mOFXhp9faXkU?usp=drive_link> |

## Final submission checklist (`README.md` §5)

| Item | Where |
| --- | --- |
| `contrib/<group>.jsonl` passes the checker, `review/<group>.csv` complete | `contrib/G08.jsonl` (10 sessions, validated), `review/G08.csv` |
| `agent/` contains the memory and citation checker | `agent/memory/m2_facts.py`, `agent/cite_check.py` |
| `MEMORY.md`, `MODEL_CARD.md`, `ERRORS.csv`, `DEVIATIONS.md` | repository root |
| adapter link in `MODEL_CARD.md` | `MODEL_CARD.md` line 6 |
| `results/`: 4 versions × 3 seeds on dev and on the secret test | `results/` — 12 dev + 12 test prediction files, with manifests |
| `submission/<group>_traces*.jsonl.gz` passes `harness.trace_export` | `submission/G08_traces_test.jsonl.gz` (12 runs, 11 172 turns, 67 032 spans) and `submission/G08_traces.jsonl.gz` (dev/contrib) |
| dashboard screenshot and report PDF with LaTeX source | `report/dashboard.png`, `report/section.pdf`, `report/section.tex` |

## Competition runs

All four versions on `secret_test_questions.jsonl` (371 conversations, 931 turns) under all
three fixed seeds — **11 172 predictions**. Every run used the `hf` backend. Fingerprints are
identical across all twelve manifests:

```
config_hash   f1c935f7080e
corpus_hash   6e449a2a1669
adapter_hash  e9e86ac543bb   (on the six A1 runs; "none" on the six A0 runs)
```

## Headline result (practice set, mean of 3 seeds, 95% CI)

| Version | Score | Accuracy | Citation F1 | Abstain F1 | Memory recall | Tokens/turn |
| --- | --- | --- | --- | --- | --- | --- |
| M0+A0 | 62.36 [55.08, 69.36] | 0.65 | 0.52 | 0.62 | 0.33 | 1697 |
| M2+A0 | **89.64** [84.21, 94.10] | 0.85 | 0.92 | 0.95 | 0.82 | 1389 |
| M0+A1 | 60.22 [54.98, 65.57] | 0.54 | 0.48 | 1.00 | 0.11 | 1605 |
| M2+A1 | 88.18 [83.99, 92.12] | 0.83 | 0.84 | 1.00 | 0.83 | 1357 |

Memory effect **+27.69** [+21.63, +33.45]; training effect **−1.61** [−5.76, +2.46];
interaction **+0.71** [−6.44, +7.57].

## Deliberately not in this archive

- **`adapters/`** — 141 MB; distributed via the Drive link above, hash `e9e86ac543bb`.
- **`traces/`** — 59 MB of raw spans. The checklist asks for the validated bundle, which is
  included in `submission/`. Raw spans available on request.
- **`secret_test_questions.jsonl`** — the instructor's file, not our work; not redistributed.
- **`.git/`**, `__pycache__/`, LaTeX build artefacts.

## Deviations

**None.** `harness/` is unmodified — only one commit in the repository history touches it, the
initial import. See `DEVIATIONS.md` for four items recorded for transparency that are *not*
deviations.
