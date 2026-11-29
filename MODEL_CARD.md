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

## Results on the practice set (mean of 3 seeds)
| Version | Score | Accuracy | Citation F1 |
| --- | --- | --- | --- |
| M0+A0 | _TODO Part D / Step 5_ | | |
| M0+A1 | _TODO Part D / Step 5_ | | |
| M2+A0 | _TODO Part D / Step 5_ | | |
| M2+A1 | _TODO Part D / Step 5_ | | |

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
<!-- At least 3 examples where the trained model is wrong, with the error code (E1 to E8).
     Fill from ERRORS.csv after Part D: run `python -m agent.errors_draft`, then verify
     each row by hand. Candidates we already expect:
       - G08-T3-01: PPC-454 ranked above PPC-457 despite the corrected "night" fact -> E4
       - DEV-T1-0010 (PPC-332): single-turn question, memory empty by construction -> E3
       - a hallucinated-id case -> E5, if cite_check's invalid_ids is non-empty anywhere
-->
_TODO after Part D._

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
