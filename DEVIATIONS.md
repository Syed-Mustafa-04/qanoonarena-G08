# DEVIATIONS.md — Group G08

List every change from the fixed rules in `harness/config.yaml` or the harness code.
If you made no changes, write "None" below and submit this file anyway.
Unreported changes remove your results from the paper and cost the Step 5 marks.

| Date | What we changed | Why | Which results it affects |
| --- | --- | --- | --- |
| — | **None.** | — | — |

`harness/` is unmodified: `git log --stat` shows no commit touching it, and every run manifest
records `config_hash f1c935f7080e` and `corpus_hash 6e449a2a1669`. Every value fixed by
`harness/config.yaml` was used as given — base model, decoding, context budgets, retrieval, all
training hyperparameters, and the three seeds 13 / 42 / 2026.

## Recorded for transparency — these are *not* deviations

Nothing below changes a value that `harness/config.yaml` fixes. They are listed so a grader does
not have to wonder.

1. **`transformers` pinned to `>=4.51,<5`.** `harness/backends.py` is frozen and calls
   `tok.apply_chat_template(..., return_tensors="pt")` then indexes `ids.shape[1]`. In
   transformers 5 that call returns a `BatchEncoding`, so `.shape` raises `AttributeError` and
   generation never runs. `requirements.txt` already asks for `transformers>=4.51`, so 4.x is
   what the harness was written against. Resolved to transformers 4.57.6, peft 0.17.1,
   trl 0.23.1, datasets 3.6.0.

2. **Micro-batch split of 1 × 8.** `per_device_train_batch_size=1`,
   `gradient_accumulation_steps=8` — effective batch 8, 464 optimizer steps. Neither field
   appears in `harness/config.yaml`; this is the starter notebook's own value, unchanged. A
   4 × 2 split with the same effective batch fails on a T4 with `OutOfMemoryError: Tried to
   allocate 4.64 GiB`, because `cross_entropy` upcasts logits of
   `4 × 2048 × 151936 × 4 bytes = 4.98 GB` in one allocation after the last layer, where
   gradient checkpointing cannot help.

3. **The three seeds were run as three separate Kaggle commits** rather than one
   `--all-seeds` process, for the secret test only. Scheduling difference only: each run is a
   separate `harness.evaluate` invocation with `--seed`, writing its own
   `results/G08_*_test_s<seed>.pred.jsonl` and manifest, identical in form to what `--all-seeds`
   produces. A single process would have exceeded Kaggle's 12-hour commit limit at roughly
   16.8 hours of wall clock.

4. **An earlier SFT run was lost to a Kaggle kernel death** at step 133 of 464, with
   `save_strategy="no"` and therefore no checkpoint. The submitted adapter comes from a single
   complete 464-step run started from scratch; no partial run was stitched to it. The relaunch
   added `save_strategy="steps", save_steps=50` purely as crash insurance, which does not affect
   training.
