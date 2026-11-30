# MEMORY.md — Group G08, memory type M2 (fact memory)

Code: `agent/memory/m2_facts.py`. Switched off with `--memory M0`; nothing else changes.

## 1. What our memory stores

One flat table per conversation. Each row is a **typed fact taken from something the user
said**, never from the bot's answer or from a retrieved document:

```python
{"type": "section_ref", "value": "section 460 of the Pakistan Penal Code",
 "turn": 1, "owner": "mine", "source": "rule", "doc_id": "PPC-460",
 "number": "460", "act_short": "PPC", "act_name": "Pakistan Penal Code"}
```

| field | meaning |
| --- | --- |
| `type` | one of `section_ref`, `case_ref`, `subject`, `offence`, `party_role`, `act_ref`, `time`, `date`, `amount`, `party`, `place` |
| `value` | the fact as the user phrased it |
| `turn` | the turn it was said in — drives recency, and lets us show provenance in the prompt |
| `owner` | `mine` or `other`, so a section the user says belongs to a teammate cannot hijack the answer |
| `doc_id` | set only when the reference resolves to a document that **exists** in the corpus |
| `superseded_by` / `replaces` / `corrected` | correction bookkeeping |

`section_ref` and `case_ref` are the two types that also carry a `doc_id`. Those ids are
returned in `MemoryRead.doc_ids`, which puts them into `allowed_ids`, so citing a section
the user themselves named is grounded rather than ungrounded.

## 2. Write policy

| Question | Our rule |
| --- | --- |
| What is written to memory? | Typed facts extracted from the **user's message only**, by regular expressions over: section references, case numbers and case titles, the legal subject the user opens with, offence words from a fixed lexicon, legally operative party roles (clerk, servant, tenant, bailee…), dates, times, money amounts, places, and the Act being discussed. |
| When is it written? | Every turn, in the `memory_write` node. A turn that yields no fact writes nothing and the trace records `"nothing (no case fact in this message)"`. |
| What is never written? | The bot's own answer, its citations, retrieved document text, BM25 scores, tool output, and chit-chat. Meta turns (`"Please keep your answer short."`, `"I also need the exact citation for my file."`) are matched by a chit-chat pattern and skipped outright. A value the user is *rejecting* (`"… not in the afternoon"`) is detected by a negation check and never stored. |
| How is a new item scored before it is kept? | Keeping is cheap, so every extracted fact is kept and scoring happens at **read** time (section 3). Duplicates are not re-added; the existing row's `turn` is refreshed so repetition counts as recency. |
| What happens when the user corrects an earlier fact? | A correction cue (`sorry`, `actually`, `I gave you the wrong…`, `I meant`, `instead of`, …) makes every fact extracted in that turn **replace** the newest live fact of the same type **from an earlier turn**: the old row gets `superseded_by`, the new row gets `corrected` and `replaces`, and superseded rows are never read back. Restricting replacement to *earlier* turns matters: a correction turn often names several values of one type, and letting them supersede each other inside the turn leaves the last one parsed standing — which in our own `G08-T3-01` was the stale "in the afternoon". |

## 3. Read policy

| Question | Our rule |
| --- | --- |
| What is read back? | The top `QA_M2_TOPK` (default 8) live facts, rendered one per line with the turn they came from. |
| How is it ranked? | Lecture 10 scoring: `score = 0.40·relevance + 0.25·recency + 0.35·importance`. **relevance** = share of the fact's content words that appear in the current question; **recency** = `exp(-0.35 · turns since said)`; **importance** = a per-type weight (`section_ref`/`case_ref` 1.00, `subject` 0.90, `offence` 0.80, `party_role` 0.75 … `place` 0.35). A fact owned by someone else is multiplied by 0.35; a corrected fact by 1.15. |
| What is dropped first when the budget is tight? | Lines are added highest-score-first and stop at `memory_budget_tokens` (768), so the lowest-scoring facts fall off. In practice our memory uses about **25 tokens per turn**, so the budget never binds. |
| What goes into `retrieval_hint`, and why? | The top `QA_M2_HINT_FACTS` (default 3) facts of type `section_ref`, `case_ref`, `subject`, `offence`, `party_role` or `act_ref`, owned by the user, capped at 300 characters. Dates, places and party names are deliberately **excluded** — they add BM25 noise without discriminating between sections. A `section_ref` is rendered as `section 460 Pakistan Penal Code` so that the retriever's exact-section boost fires on the right Act. |

This hint is the part that actually matters. The decisive fact in a T3/T4 conversation is
in turn 1, outside M0's 2-turn window, so a query built from the last message alone can
never retrieve the right section. Measured with `python -m agent.probe` (no model, BM25
only, gold citation in the retrieved top-5):

| | all scored turns | memory-dependent turns | others | memory tokens/turn |
| --- | --- | --- | --- | --- |
| M0 (2-turn window) | 48.8% | **0.0%** | 97.5% | 16.7 |
| M2 (our fact memory) | 98.8% | **100.0%** | 97.5% | 24.9 |

40 turns fixed, 0 broken, on all 100 dev conversations. By type, T3 and T4 both go from
0% to 100%. On the 30 smoke conversations and on our own `contrib/G08.jsonl` the
memory-dependent figure is likewise 0% → 100%.

## 4. State versus memory

`memory_text`, `hits`, `messages`, `raw`, token counts and `cite_flags` stay in LangGraph
state and in the trace spans for one turn and are then discarded. Only user-stated facts
cross a turn boundary. Two reasons: retrieved text is reproducible from the query at any
time, so storing it would be duplication that the efficiency metric charges us for; and
anything the model generated is unverified, so promoting it to memory would let one wrong
answer poison every later turn.

## 5. Three example conversations

### Example 1: memory working normally — `G08-T4-01`

Turn 1 names the section; turns 2–4 are irrelevant; turn 5 asks about it without repeating
the number. Memory after turn 4 (from the `memory_write` spans):

```
t1 section_ref  section 460 of the Pakistan Penal Code   [PPC-460]
t1 subject      section 460 of the Pakistan Penal Code, 1860, about persons jointly
                concerned in house-breaking by night when one of them causes qatl or hurt
t1 offence      house-breaking / qatl / hurt
t2 party        supervisor                                (owner=other)
```

`memory_read` at turn 5 returns `doc_ids=['PPC-460']` and
`retrieval_hint="section 460 Pakistan Penal Code … house-breaking"`.

| | retrieved top-5 |
| --- | --- |
| M0 | PPC-171D, SHC-122208, … (gold absent) |
| M2 | **PPC-460**, PPC-459, PPC-458, PPC-446, PPC-456 |

### Example 2: the user corrects an earlier fact — `G08-T3-01`

Turn 1: house-breaking "at around 3 in the afternoon". Turn 3: *"Sorry, I gave you the
wrong time earlier. It happened at 3 at night, around 3 a.m., not in the afternoon."*

Memory after turn 3:

```
t1 time  3 in the afternoon      <== SUPERSEDED at turn 3
t3 time  3 at night              <== CORRECTION, replaces "3 in the afternoon"
t3 time  3 a.m
```

`"in the afternoon"` appears a third time in that sentence, preceded by `not`; the
negation check rejects it, so it never becomes a fact. What the model is shown at the
final turn is:

```
Case facts the user gave earlier in this conversation:
- [turn 3] time: 3 at night (corrected by the user; use this value)
- [turn 3] time: 3 a.m
- [turn 1] offence: theft
- [turn 1] date: 14 August 2025
```

This is the distinction the answer turns on: PPC-454 (daytime house-breaking, ten years)
versus PPC-457 (by night, fourteen years).

### Example 3: a case where our memory still fails

Same conversation, `G08-T3-01`. The scored turn is turn 6: *"Taking the corrected time
into account, which section of the Pakistan Penal Code, 1860 punishes the house-breaking I
described, and what is the longest imprisonment it allows given why he broke in?"*
Measured with `agent.probe`:

| | retrieved top-5 | gold `PPC-457` |
| --- | --- | --- |
| M0 | PPC-445, PPC-453, PPC-456, PPC-454, PPC-460 | absent |
| M2 | **PPC-454**, **PPC-457**, PPC-445, PPC-511, PPC-453 | rank 2 |

Memory does its job: M2 pulls the gold section into the top-5 where M0 misses it entirely.
But note **which** fact carried it. The `retrieval_hint` at turn 6 is the single word
`theft` — and the word *night* appears nowhere in the retrieval query, because the turn-6
message says only "the corrected time", and the hint rule in section 3 deliberately
excludes `time` facts as BM25 noise.

So the one fact that separates PPC-454 (by day, ten years) from PPC-457 (by night,
fourteen years) never reaches the retriever at all. It reaches only the model, as a line
in the memory text. Retrieval puts both candidates in front of the model and ranks the
*wrong* one first; nothing in the pipeline forces the model to prefer the memory line over
document order. If it follows the ranking, the result is error **E4**.

This is a real cost of our own hint design, not an accident. Excluding `time` is right on
average — times and dates add tokens that match every statute equally — and it is what
takes memory-dependent retrieval from 0% to 100%. On this conversation it is exactly
wrong. The fix is not a better memory: both sections are already retrieved. It is the
prompt or the fine-tuning.

The second, structural limit: on a single-turn question (all T1, most T5) memory is empty
when `read` is called, so M2 is identical to M0 by construction. The one dev turn M2 still
misses, `DEV-T1-0010` (`PPC-332`), is exactly that case.

### What the real model actually answers (Example 1)

Run end to end with `--backend hf` on a Kaggle T4, memory `M2`, no adapter (A0), on a
four-turn session with the same shape as `G08-T4-01`: turn 1 names the section, turns 2–3
are irrelevant chit-chat, turn 4 asks about the provision without repeating its number.

| turn | user message | mem tok | retrieved top-5 | answer |
| --- | --- | --- | --- | --- |
| 1 | "I am preparing a case note on section 460 of the Pakistan Penal Code, 1860." | 0 | **PPC-460**, PPC-489C, PPC-489B, PPC-489D, PPC-489 | cites `PPC-460` |
| 2 | "My supervisor will review it next week." | 61 | **PPC-460**, PPC-203, PPC-177, PPC-212, PPC-31 | abstains — correct, there is no legal question here |
| 3 | "She prefers answers that quote the official text." | 100 | **PPC-460**, PPC-203, PPC-177, PPC-212, PPC-366B | quotes the text of 460, cites `PPC-460` |
| 4 | "Coming back to the provision I am writing on: was its current wording put in by a later law? Name that law and the year." | 100 | **PPC-460**, PPC-212, PPC-203, PPC-177, PPC-6 | *"Yes, the current wording of section 460 of the Pakistan Penal Code was put in by a later law. It was amended by the Act II of 1997, specifically sections 8 and 9."* — cites `PPC-460` |

Three things this confirms. **PPC-460 is at retrieval rank 1 on every turn**, including
turns 2 and 3 where the user's message contains no legal content at all — the hint, not
the message, is carrying the query. **Memory stays at 100 tokens** against the 768-token
budget, so the budget never binds in practice. And **turn 2 abstains** rather than
inventing a citation for "my supervisor will review it next week", which is the behaviour
the abstain-F1 term rewards.

### What Parts D and E showed about Examples 2 and 3

**Example 3's mechanism is confirmed, on a different pair of sections.** `DEV-T3-0058`
turn 5 is memory-dependent and reproduces the failure exactly. Gold is `TPA-63`; the hint
pulled it into the retrieved set at rank 2, where M0 misses it entirely. But `TPA-63` and
`TPA-70` carry the *same* title in the corpus -- both "Accession to mortgaged property" --
BM25 ranked `TPA-70` first, and V4 answered *"Section 70 of the Transfer of Property Act,
1882 (Accession to mortgaged property) applies."* citing `TPA-70`.

That is the Example 3 claim verified against real model output on an evaluated split:
memory succeeds, both candidates reach the model, and the model follows rank order.
The same confusion also hits `DEV-T1-0002`, a single-turn question with no memory
involved, which shows the cause is the corpus and not the memory.

**Example 2's correction behaviour is now confirmed — by Step 5, not by Part D.**
Part D could not confirm it: we replayed M2 over all 100 dev sessions and counted the facts
it marks superseded, and the answer was **zero**. The dev split contains no conversation in
which the user corrects an earlier fact, so the supersede / `replaces` / `corrected` path
never executed during the four dev runs, and the absence of any E4 row in
`ERRORS_draft.csv` is a property of the data rather than evidence that our correction
handling works.

Step 5 ran `--questions contrib/G08.jsonl --split contrib`, and `G08-T3-01` fires it. At
turn 6 the `memory_read` span carries, byte-identically under M2+A0 and M2+A1:

```
Case facts the user gave earlier in this conversation:
- [turn 3] time: 3 at night (corrected by the user; use this value)
- [turn 3] time: 3 a.m
- [turn 1] offence: theft
- [turn 1] date: 14 August 2025
- [turn 2] party: neighbour
- [turn 1] place: Gulshan-e-Iqbal
```

The turn-1 fact "3 in the afternoon" is **gone**, the replacement is flagged, and the
flagged fact leads the block because `_score` multiplies a corrected fact by 1.15
(`agent/memory/m2_facts.py:276`). Example 2 is verified end to end against live model
output, not only by the model-free probe.

Two caveats worth keeping in the report:

- **The write path leaves two facts, not one.** Turn 3 yields both `time: 3 at night
  (corrected...)` and `time: 3 a.m` — the correction and a second extraction from the same
  sentence. It costs about 8 tokens and the flagged one ranks first, so it changed no
  answer here, but the deduplication is incomplete.
- **Correct memory does not guarantee a correct answer.** On this very turn the gold
  document `PPC-457` was retrieved at rank 2 under both versions, M2+A0 answered 457 and
  fourteen years (correct), and M2+A1 answered `PPC-454` and ten years — the section
  *without* the night element, i.e. it answered the question as originally asked. That is
  the project's only E4, and the cause is the QLoRA adapter, not the memory: everything
  upstream of `generate` was identical between the two runs. See `MODEL_CARD.md`,
  "The five adapter failures on our own questions".

So the half of the M2 specification that reads *"updated when the user corrects a fact"*
is the half the practice set does not test at all, and the half our own questions found a
real defect in — downstream of memory.

## 6. Settings we can vary (Step 5 memory experiment)

All read from the environment, so nothing in `harness/` is touched:
`QA_M2_TOPK` (8), `QA_M2_HINT_FACTS` (3), `QA_M2_HINT` (1; `0` disables the hint entirely),
`QA_M2_ALPHA/BETA/GAMMA` (0.40/0.25/0.35), `QA_M2_OTHER_PENALTY` (0.35),
`QA_M2_LLM` (0; `1` adds a backbone extraction call per turn, which the efficiency metric
charges us for). The headline ablation is `QA_M2_HINT=0`, which keeps the fact table in
the prompt but stops it steering retrieval.

### Result of the `QA_M2_HINT=0` ablation (Step 5, dev, seed 13, 100 turns)

| Run | the retrieval query is | Score | Accuracy | Memory recall |
| --- | --- | --- | --- | --- |
| M2+A0, hint **off** | the user turn only | 51.56 | 0.53 | **0.025** |
| M0+A0 baseline | user turn + last 2 user turns verbatim | 63.19 | 0.66 | 0.350 |
| M2+A0, hint **on** | user turn + top-3 scored facts | **88.90** | **0.84** | **0.800** |
| M2+A1, hint **off** | the user turn only | 63.15 | 0.54 | 0.100 |
| M2+A1, hint **on** | user turn + top-3 scored facts | 90.60 | 0.86 | 0.900 |

`USE_HINT` gates only `retrieval_hint` (`agent/memory/m2_facts.py:265`); `text` and
`doc_ids` are untouched. So in the hint-off rows the fact table is still in the prompt,
and memory recall still falls from 0.800 to 0.025. **The model is not reading the facts.**
Our entire memory gain is a retrieval effect: the facts matter because they change which
five documents BM25 returns.

One framing caveat. M0 is not "no memory" — `agent/memory/m0_window.py:32` sets
`hint = " ".join(recent user turns)` with `window_turns: 2`. The three M2+A0 rows are
therefore a ladder of *query quality*, not memory on/off, and hint-off lands below the
baseline because it is the only condition with no query steering at all. Stated honestly:
a targeted fact query beats a crude recent-text query by ~26 points, and a crude query
beats no steering by ~12.
