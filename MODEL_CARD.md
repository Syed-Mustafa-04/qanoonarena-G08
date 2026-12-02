# MODEL_CARD.md — Group G08, training type A1

## Adapter
| Item | Value |
| --- | --- |
| Download link (Hugging Face or Google Drive) | <https://drive.google.com/drive/folders/1hxWW5Qh87wjlK9HCaAl2mOFXhp9faXkU?usp=drive_link> |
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

Step 5 sweep: dev split, 100 scored turns per seed, **all three seeds (13, 42, 2026)** as
fixed by `harness/config.yaml`. Brackets are 95% bootstrap CIs from
`python -m harness.summarize --group G08 --split dev`; the LaTeX form is in
`report/table_2x2.tex`.

| Version | Score | Accuracy | Citation F1 | Abstain F1 | Memory recall | tok/turn |
| --- | --- | --- | --- | --- | --- | --- |
| V1 M0+A0 (baseline) | 62.36 [55.08, 69.36] | 0.65 | 0.52 | 0.62 | 0.33 | 1697 |
| V2 M2+A0 | **89.64** [84.21, 94.10] | **0.85** | **0.92** | 0.95 | 0.82 | 1389 |
| V3 M0+A1 | 60.22 [54.98, 65.57] | 0.54 | 0.48 | **1.00** | 0.11 | 1605 |
| V4 M2+A1 | 88.18 [83.99, 92.12] | 0.83 | 0.84 | **1.00** | **0.83** | 1357 |

| Effect | Estimate | 95% CI |
| --- | --- | --- |
| memory (M2) | **+27.69** | [+21.63, +33.45] |
| training (A1) | -1.61 | [-5.76, +2.46] |
| interaction | +0.71 | [-6.44, +7.57] |

`ungrounded_rate` is 0.000 for all four versions on all three seeds, with `QA_CITE_POLICY`
at its default `drop` (`agent/cite_check.py:33`).

**Memory is the whole effect.** +27.69 points with a CI nowhere near zero. Training is
indistinguishable from zero and point-negative; the interaction is +0.71 with a CI six
points wide on either side. The 2x2 is effectively a 1x2.

### The seed-13 result did not replicate, and that is itself a finding

Step 4 Part D ran seed 13 only. There V4 (90.60) beat V2 (88.90) and the interaction
looked like +4.30, which we read as "A1's value is conditional on memory". Three seeds
reverse the ordering and collapse the interaction to +0.71:

| Version | s13 | s42 | s2026 | mean | spread |
| --- | --- | --- | --- | --- | --- |
| M0+A0 | 63.19 | 62.09 | 61.84 | 62.37 | 1.35 |
| M0+A1 | 60.62 | 59.90 | 60.15 | 60.22 | 0.72 |
| M2+A0 | 88.90 | 90.14 | 89.88 | 89.64 | 1.24 |
| M2+A1 | 90.60 | **83.55** | 90.38 | 88.18 | **7.05** |

M2+A1's spread is more than five times any other version's, driven by seed 42 (accuracy
0.78 against 0.86 and 0.85). The adapter does not merely fail to help on average -- it
makes the system less stable run to run. Decoding is `temperature: 0.2, top_p: 0.9`, so
the seed is a genuine source of variance. Had we reported one seed we would have claimed
an interaction effect that three seeds do not support.

### Where each factor acts

`accuracy_by_family`, from `report/dashboard.json` (3-seed means):

| Family | M0+A0 | M0+A1 | M2+A0 | M2+A1 |
| --- | --- | --- | --- | --- |
| T1 single-turn | 0.92 | 0.90 | 0.92 | 0.90 |
| T2 case law | 0.75 | 0.60 | 0.75 | 0.60 |
| T3 multi-turn memory | 0.28 | 0.05 | **0.90** | **0.93** |
| T4 amendment | 0.37 | 0.17 | 0.73 | 0.72 |
| T5 abstain | 0.95 | 1.00 | 0.95 | 1.00 |

Memory acts almost entirely on T3 (0.28 -> 0.90) and T4 (0.37 -> 0.73), the two families
that need a fact from an earlier turn, and leaves T1, T2 and T5 unchanged to three
decimals -- the correct null result for families with nothing to remember. A1 moves T2
down 0.15 and T5 up 0.05 by the same amount in both memory conditions, so its effect there
is additive and memory-independent. The only genuine interaction is on T3 (0.90 -> 0.93),
which is three or four turns.

**What A1 actually did.** Part D's reading was that A1 buys abstention: `abstain_f1` of
1.000 against the baseline's 0.62, a liability without memory and an asset with it. The
first half survives -- both A1 versions hold `abstain_f1` at exactly 1.000 on every seed.
The second half does not: V4 does not beat V2 over three seeds, and the contrib run below
shows the abstention does not generalise off the dev split at all.

Read across the families, A1's trade is: refuse more (T5 0.95 -> 1.00), answer less fully
(T2 0.75 -> 0.60), and collapse where the answer needs a remembered fact and memory is
absent (T3 0.28 -> 0.05, T4 0.37 -> 0.17). That is a model trained to be terse and
cautious on a 1851-example set of short answers. It is not a model that knows more law.

### Ablation: memory helps because it rewrites the query, not because the model reads it

`QA_M2_HINT=0` (`agent/memory/m2_facts.py:57`) zeroes `retrieval_hint` and changes nothing
else: the fact table still goes into the prompt and `doc_ids` is still returned. Dev, seed
13, 100 turns.

| Run | retrieval query is | Score | Accuracy | Memory recall |
| --- | --- | --- | --- | --- |
| M2+A0, hint **off** | the user turn only | 51.56 | 0.53 | **0.025** |
| M0+A0 baseline | user turn + last 2 user turns verbatim | 63.19 | 0.66 | 0.350 |
| M2+A0, hint **on** | user turn + top-3 scored facts | **88.90** | **0.84** | **0.800** |
| M2+A1, hint **off** | the user turn only | 63.15 | 0.54 | 0.100 |
| M2+A1, hint **on** | user turn + top-3 scored facts | 90.60 | 0.86 | 0.900 |

Memory recall falls 0.800 -> 0.025 while the facts are still sitting in the prompt. The
model is not reading them. Essentially the whole 27.69-point memory effect is a
*retrieval* effect: the facts matter because they change which five documents BM25
returns, not because they are shown to the generator.

One caveat on the framing. M0 is not "no memory": `agent/memory/m0_window.py:32` builds a
hint from the last two user turns verbatim. So these rows are a ladder of query quality
rather than a presence/absence contrast, and hint-off scores *below* the baseline because
it is the only condition with no query steering at all. The honest statement of the result
is that a targeted fact-based query beats a crude recent-text query by about 26 points,
and a crude query beats none by about 12.

### Our own questions (`contrib/G08.jsonl`) -- where the adapter breaks

10 sessions, 10 scored turns, seed 13. These are the only questions in the project that
contain user corrections; dev contains none (`MEMORY.md` section 5).

| Version | Score | Accuracy | Citation F1 | Abstain F1 | Memory recall |
| --- | --- | --- | --- | --- | --- |
| M0+A0 | 56.00 | 0.60 | 0.50 | 0.67 | 0.00 |
| M0+A1 | 43.00 | 0.30 | 0.38 | 0.67 | 0.00 |
| M2+A0 | **89.42** | **0.90** | 0.83 | **1.00** | **0.75** |
| M2+A1 | 52.75 | 0.40 | 0.50 | 0.67 | 0.25 |

M2+A0 scores 89.42, consistent with its 89.64 on dev. **M2+A1 falls to 52.75** -- a
37-point gap that appears nowhere on dev. It loses five of the ten turns that M2+A0 gets
right, and its dev-set `abstain_f1` of 1.000 drops to 0.667 on questions it was not tuned
against.

**The supersede path fires.** `G08-T3-01` corrects the time of a burglary at turn 3
("Sorry, I gave you the wrong time earlier... It happened at 3 at night, around 3 a.m.,
not in the afternoon"). At turn 6 the memory block reads, byte-identically under A0 and
A1:

```
Case facts the user gave earlier in this conversation:
- [turn 3] time: 3 at night (corrected by the user; use this value)
- [turn 3] time: 3 a.m
- [turn 1] offence: theft
- [turn 1] date: 14 August 2025
- [turn 2] party: neighbour
- [turn 1] place: Gulshan-e-Iqbal
```

The turn-1 fact "3 in the afternoon" is gone. This is the first direct evidence in the
project that the supersede machinery runs against the live model, because no dev session
triggers it. It does leave two surviving time facts from turn 3 rather than one; the
flagged one scores higher and leads, so it costs about 8 tokens and no accuracy.

Single-seed smoke check run immediately after training (`M0+A1`, seed 13, first 8 dev
conversations, 8 scored turns) -- **not** a reported result, only a check that the adapter
loads and answers:

```json
{"score": 63.12, "accuracy": 0.875, "citation_f1": 0.875, "abstain_f1": 0.0,
 "memory_recall": 0.0, "efficiency": 1.0, "tokens_per_turn": 1091.8,
 "latency_p50_ms": 9330, "latency_p95_ms": 16655, "ungrounded_rate": 0, "n_turns": 8}
```

`memory_recall` is 0.0 because this check ran with `--memory M0`; `abstain_f1` is 0.0
because none of those 8 turns is an abstain case.

## Known failure cases

### Dev split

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

**Dev has no E4, and that is a property of the data.** E4 ("memory carried a value the user had corrected") cannot occur on dev: replaying M2 over all 100 dev sessions marks **zero** facts superseded, because the split contains no corrections. The supersede machinery is exercised only by `contrib/G08.jsonl`, which Step 5 ran -- see below, and `MEMORY.md` section 5.

### The five adapter failures on our own questions

The contrib run isolates the adapter cleanly, because M2+A0 and M2+A1 share the memory
state, the retrieval query and the retrieved set on every one of these turns. Where they
differ, the adapter is the only thing that changed. All five are failures of **V4, the
submitted version**, on turns V2 answers correctly.

**4. `G08-T3-01` turn 6 -- E4, the only one in the project.** Memory carried
`time: 3 at night (corrected by the user; use this value)` and gold `PPC-457`
(house-breaking by night) was retrieved at **rank 2** under both versions. M2+A0 answered
*"Section 457 ... because it occurred by night and was intended to commit theft. The
longest imprisonment allowed is fourteen years"* -- correct, `memory_recall` 1. M2+A1
answered *"Section 454 ... (Lurking house trespass or house-breaking in order to commit
offence) ... The longest imprisonment it allows given why he broke in is ten years"* --
`PPC-454` is the version **without** the night element, i.e. the model answered the
question as originally asked and ignored the correction, with `memory_recall` 0. Memory
held the corrected value and flagged it; the adapter overrode it. This is the E4 that
could not occur on dev.

**5. `G08-T5-01` turn 3 -- E6, a fabricated figure.** Gold is abstain: the Sindh Rented
Premises Ordinance, 1979 is not in the corpus. M2+A0 abstained. M2+A1 answered *"The
maximum rent increase a landlord in Karachi can impose each year is 10%."* -- a number
with no source, citing nothing. The same adapter scores `abstain_f1` 1.000 on dev. The
caution it learned is a property of the dev distribution, not a property of the model.

**6. `G08-T1-01` turn 1 -- E8, degenerate repetition into a truncated output.** M2+A1
emitted nested JSON that the parser captured whole (`parse_ok` 0, zero citations), and the
text loops: *"a promise to give property or valuable security or interest in property or
valuable security or interest in property or..."* until it hits `max_new_tokens: 384`.
Latency 59.4 s against M2+A0's 14.4 s on the same turn. It also named section 18 of the
Contract Act where gold is `CA-25`. **All three parse failures in the whole project have
`tokens_out` exactly 384** -- `DEV-T4-0069` turn 4 under M2+A0 seed 42, and `G08-T1-01`
under both A1 versions -- so every E8 we have is this one mechanism: a loop that runs into
the generation cap. M0+A1 loops on the same question, so it is the adapter, not memory.

**7. `G08-T2-01` turn 1 -- E3, right citation, answer too thin to score.** M2+A1 cited
`SHC-137333` correctly and answered in 34 tokens: *"The court's decision: dismissed."*
M2+A0 used 165 tokens and included the reasoning gold requires (a civil dispute converted
into criminal proceedings). This is the T2 0.75 -> 0.60 drop in the family table, in one
turn: the SFT set taught brevity and brevity loses content marks.

**8. `G08-T4-01` turn 5 -- E2, an older amendment.** Gold: section 460 PPC was substituted
by Act II of 1997, ss. 8 and 9. Both versions retrieved and cited `PPC-460`. M2+A0 gave
Act II of 1997. M2+A1 gave *"the Pakistan Penal Code (Amdt.) Act, 1980 (21 of 1980),
s. 2"* -- a real but superseded amendment from the same document's notes. Textbook E2.

**What this changes about the error distribution.** `ERRORS_draft.csv` on dev gives
`E5: 36, E3: 28, E7: 21, E1: 4, E6: 1` and **no E2, E4 or E8 at all**. Ten of our own
questions produce one E4, one E6, one E8, one E2 and one E3. The dev split is not a
representative sample of the ways this system fails; it simply never asks it to handle a
correction, and it rarely catches the adapter looping. Any claim we make about failure
modes from dev alone understates both.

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
