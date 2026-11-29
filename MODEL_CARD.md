# MODEL_CARD.md — Group G08, training type A1

## Adapter
| Item | Value |
| --- | --- |
| Download link (Hugging Face or Google Drive) | _TODO: upload `adapters/a1` and paste the link_ |
| Base model | Qwen/Qwen3-4B-Instruct-2507 (from harness/config.yaml) |
| Method | QLoRA SFT (A1 — no DPO; our lottery draw was M2 + A1) |
| Adapter hash (from the run manifest `adapter_hash`) | **`e9e86ac543bb`** |
| Adapter size on disk | 142 MB (`adapters/a1`) |

Quantisation at training time: 4-bit NF4, double quantisation, fp16 compute dtype
(`BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
bnb_4bit_compute_dtype=float16, bnb_4bit_use_double_quant=True)`), which is the
`load_in_4bit: true` setting in `harness/config.yaml`.

LoRA was applied to all seven projection matrices:
`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`.

## Training data
| Item | Value |
| --- | --- |
| Source | `python -m harness.build_sft_data` on the train split |
| Number of SFT examples | **1851** (budget cap is 2000) |
| Leakage check passed (paste the output line) | `OK: no overlap with evaluation questions.` |
| A2 only: number of preference pairs | n/a — we are A1 |
| A2 only: how the rejected answers were made | n/a — we are A1 |

Format: prompt–completion pairs with `completion_only_loss=True`, so the loss is
computed on the answer only and never on the retrieved documents in the prompt.

## Settings (must match harness/config.yaml)
| Setting | Value |
| --- | --- |
| Epochs | 2 |
| LoRA r / alpha / dropout | 16 / 32 / 0.05 |
| Learning rate (SFT) | 2e-4, cosine schedule, warmup ratio 0.03 |
| DPO beta and learning rate (A2) | n/a — we are A1 |
| Max sequence length | 2048 |
| Seed | 13 |

Config fingerprints at training time: `config_hash f1c935f7080e`,
`corpus_hash 6e449a2a1669`.

**Batching.** 464 optimizer steps, effective batch size 8
(`per_device_train_batch_size=1`, `gradient_accumulation_steps=8`), i.e.
1851 examples × 2 epochs = 3702 example-passes. `harness/config.yaml` does not fix the
micro-batch split, so this is the starter notebook's setting, unchanged.

We did attempt `per_device_train_batch_size=4, gradient_accumulation_steps=2` — the same
effective batch and the same 464 steps, intended to amortise the 4-bit dequantisation
cost — but it fails on a T4 with `OutOfMemoryError: Tried to allocate 4.64 GiB`. The
constraint is the loss, not the activations: `cross_entropy` upcasts the logits, which
are `batch × seq_len × vocab_size = 4 × 2048 × 151936 × 4 bytes = 4.98 GB` in a single
allocation. Gradient checkpointing cannot help, because the logits are produced after the
last layer. Recorded here because it is the reason this configuration is slow rather than
an arbitrary choice.

## Cost
| Item | Value |
| --- | --- |
| GPU | Kaggle Tesla T4, 15.6 GB (2× T4 session; SFT used one) |
| Training time (wall clock) | **421.5 min = 7.02 h** (`464/464 steps, 7:00:44, Epoch 2/2`) |
| GPU-hours | 7.0 |

Throughput was ~54 s per optimizer step. Peak memory left roughly 4 GB headroom on the
training GPU (`free GPU mem after load: 13.3 GB` of 14.56 GiB usable).

**Provenance note.** An earlier attempt at this run was lost to a Kaggle kernel death at
step 133 of 464, with `save_strategy="no"` and therefore no checkpoint to resume from.
The adapter described here comes from a single complete 464-step run started from
scratch; no partial run was stitched to it. The relaunch added `save_strategy="steps",
save_steps=50` purely as crash insurance, which does not affect training.

## Training curves

![SFT training loss](report/sft_loss.png)

Raw history in `report/sft_training.json` (46 logged points, every 10 steps).

| step | 10 | 30 | 50 | 100 | 200 | 300 | 400 | 460 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| loss | 1.2112 | 0.2938 | 0.2150 | 0.2232 | 0.1701 | 0.1532 | 0.0711 | 0.1374 |

Two observations worth making in the report:

1. **Most of the fitting happens in the first ~50 steps.** Loss falls 1.2112 → 0.2150 by
   step 50 and then declines only slowly for the remaining 414 steps. The fixed 2-epoch
   budget is well past the point of diminishing returns on this dataset; we ran it in
   full because `epochs: 2` is fixed by `harness/config.yaml`.
2. **Epoch 2 (from ~step 232) does lower training loss**, from roughly 0.17–0.20 to
   0.10–0.14. Whether that is learning or memorisation is answered by the dev score, not
   by this curve — see the results table below.

## Results on the practice set

Step 4 Part D, dev split (100 scored turns), **seed 13 only**. The 3-seed means the
template asks for arrive with the Step 5 sweep; these are single-seed and the intervals
below are bootstrap over turns within that one seed, not over seeds.

| Version | Score | Accuracy | Citation F1 | Abstain F1 | Memory recall | tok/turn |
| --- | --- | --- | --- | --- | --- | --- |
| V1 M0+A0 (baseline) | 63.19 | 0.660 | 0.525 | 0.623 | 0.350 | 1695 |
| V2 M2+A0 | 88.90 | 0.840 | **0.912** | 0.950 | 0.800 | 1388 |
| V3 M0+A1 | 60.62 | 0.550 | 0.475 | 1.000 | 0.125 | 1604 |
| V4 M2+A1 | **90.60** | **0.860** | 0.850 | 1.000 | **0.900** | 1356 |

| Effect | Estimate | 95% CI |
| --- | --- | --- |
| memory (M2) | **+27.89** | [+21.63, +33.88] |
| training (A1) | -0.21 | [-4.80, +4.46] |
| interaction | +4.30 | [-4.67, +13.27] |

`ungrounded_rate` is 0.000 for all four versions, with `QA_CITE_POLICY` at its default
`drop` (`agent/cite_check.py:33`).

**What A1 actually did.** The training effect on the composite score is indistinguishable
from zero, and V3 (60.62) sits below the untrained baseline (63.19). But A1 is not inert:
both A1 versions score `abstain_f1` of exactly 1.000, against 0.623 for V1. The adapter
learned to refuse when the retrieved documents do not support an answer. Without memory
that is a liability -- V3 abstains to a perfect abstain-F1 while accuracy falls 0.660 ->
0.550 and memory recall collapses to 0.125. With memory supplying the facts the same
caution pays: V4 keeps `abstain_f1` 1.000 *and* posts the best accuracy and memory recall
of the four. The hypothesis that A1's value is conditional on M2 is what the interaction
term measures, and on one seed its CI spans zero. Step 5 tests it.

One cost: V2 beats V4 on citation F1 (0.912 vs 0.850). The adapter buys abstention and
memory recall at some expense of citation precision.

Run manifests, all four: `prompt_hash 20043fdea53f`, `config_hash f1c935f7080e`,
`corpus_hash 6e449a2a1669`; the A1 runs carry `adapter_hash e9e86ac543bb`. Wall clock
2776.8 / 2529.3 / 2292.0 / 2233.2 s for V1 / V2 / V3 / V4 on 2x Tesla T4.

Single-seed smoke check run immediately after training (`M0+A1`, seed 13, first 8 dev
conversations, 8 scored turns) — **not** the reported result, only a check that the
adapter loads and answers:

```json
{"score": 63.12, "accuracy": 0.875, "citation_f1": 0.875, "abstain_f1": 0.0,
 "memory_recall": 0.0, "efficiency": 1.0, "tokens_per_turn": 1091.8,
 "latency_p50_ms": 9330, "latency_p95_ms": 16655, "ungrounded_rate": 0, "n_turns": 8}
```

`memory_recall` is 0.0 because this check ran with `--memory M0`; `abstain_f1` is 0.0
because none of those 8 turns is an abstain case. Note `latency_p50_ms` 9330 against
~5500 ms for the un-adapted base model — the adapter roughly doubles per-turn latency,
which matters for the efficiency term and for planning the Step 5 sweep.

## Known failure cases

From `ERRORS_draft.csv` (90 drafted rows over 109 failed turns), restricted to **V4
M2+A1**, the submitted version. Answers quoted verbatim from
`results/G08_M2+A1_dev_s13.pred.jsonl`.

**1. `DEV-T1-0010` turn 1 -- E1, the gold document never reached the model.**
Question: *"Which section of the Pakistan Penal Code, 1860 deals with hurt?"* Gold is
`PPC-332` ("Hurt"). Retrieved top-5: `PPC-337I, PPC-337G, PPC-397, PPC-336B, PPC-337J` --
`PPC-332` is absent. The model answered *"Section 336 of the Pakistan Penal Code, 1860
deals with Hurt."* and **cited nothing**: it proposed a section outside `allowed_ids` and
the `drop` policy removed the citation. This is a single-turn T1 question, so memory is
empty by construction and M2 is identical to M0 -- no memory change can fix it. The cause
is BM25: "hurt" matches a dozen sections in the 337 series more strongly than the general
section 332.

**2. `DEV-T1-0002` turn 1 and `DEV-T3-0058` turn 5 -- E5, two sections with the same
title.** `TPA-63` and `TPA-70` are *both* titled "Accession to mortgaged property" in
`harness/corpus/statutes.jsonl`. Gold is `TPA-63`; in both turns BM25 ranks `TPA-70`
first and `TPA-63` second, and in both the model answered *"Section 70 of the Transfer of
Property Act, 1882 ... Accession to mortgaged property"* citing `TPA-70`.

`DEV-T3-0058` is the instructive one: it is memory-dependent, and memory did its job --
the hint pulled `TPA-63` into the retrieved set at rank 2, where M0 would have missed it.
Both candidates were in front of the model with identical headings, and it took the one
ranked first. Nothing in the retrieval signal distinguishes them, so this is not a memory
failure and not an adapter failure; it is a corpus ambiguity that only the answer text
resolves.

**3. `DEV-T4-0078` turn 4 -- E5, right document retrieved first, wrong one cited.**
Question: *"Has this section been amended? Which law made the most recent change, and in
which year?"* Gold `PPC-338H`, retrieved **at rank 1**. The model cited `PPC-126` (rank 5)
and quoted its amendment note instead: *"Subs. by A. O., 1949, Sch., for 'India'."*
against the correct *"Ins. by Act No II of 1997, s.7."* Retrieval and memory both
succeeded; the generation step grounded itself in the wrong retrieved document.

**Pattern.** Of 14 drafted M2+A1 rows, 11 are E5, and 8 of those are `DEV-T2-*` turns
where the drafter's note says `CHECK BY HAND: content` -- the right document was retrieved
*and* cited, but a content string was missing from the answer. Those are candidates for
recoding during the human verification pass; E5 is the drafter's fall-through
(`agent/errors_draft.py:167`), not a confident diagnosis.

**No E4 anywhere, and that proves nothing.** E4 ("memory carried a value the user had
corrected") cannot occur on dev: replaying M2 over all 100 dev sessions marks **zero**
facts superseded, because the split contains no corrections. The supersede machinery is
exercised only by `contrib/G08.jsonl`, which Part D did not run. See `MEMORY.md` section 5.

## Deviations
None. `DEVIATIONS.md` is empty.

For the record, two things that are **not** deviations:

- **`transformers` pinned to `>=4.51,<5`.** `harness/backends.py` is frozen and calls
  `tok.apply_chat_template(..., return_tensors="pt")` then indexes `ids.shape[1]`. In
  transformers 5 that call returns a `BatchEncoding`, so `.shape` raises
  `AttributeError` and generation never runs. `requirements.txt` already asks for
  `transformers>=4.51`, so 4.x is what the harness was written against. Resolved to
  transformers 4.57.6 / peft 0.17.1 / trl 0.23.1 / datasets 3.6.0.
- **The micro-batch split (1 × 8).** Not fixed by `harness/config.yaml`; it is the
  starter notebook's own value and we did not change it.
