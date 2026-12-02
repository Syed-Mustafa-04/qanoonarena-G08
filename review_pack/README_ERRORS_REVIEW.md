# G08 — error review: how to fill your sheet

**What this is.** The assignment requires us to label **60 failed turns** in `ERRORS.csv`
(`README.md:143`). A script has already drafted a code for each one, but the drafter is a
heuristic and is wrong on a fair number of rows. The assignment requires a **human** to read each
row against its trace and correct it.

**Take this seriously: the viva asks about individual rows.** If you mark a row, be ready to say
why. A row you cannot defend is worse than a row you dropped.

---

## Your file

| File | Who | Rows |
| --- | --- | --- |
| `ERRORS_review_part1.csv` | Talha Qamar (i230013) | 24 |
| `ERRORS_review_part2.csv` | Hassan Abid (i230064) | 24 |
| `ERRORS_review_part3.csv` | Syed Mustafa (i230661) | 24 |

72 rows between us, and we only need 60 keeps — so there is room to reject a dozen you are not
sure about. Open in Excel or Google Sheets. **Only two columns are yours to fill:**

- **`FINAL_CODE`** — the code you believe is correct: `E1`–`E8`.
- **`KEEP`** — `yes` if this row goes into the submission, `no` if it should be dropped.

`reviewer_comment` is optional but helps at the viva. Leave every other column alone.

---

## The eight codes

| Code | Meaning | The question to ask |
| --- | --- | --- |
| **E1** | did not find the right document | Is the gold citation missing from `retrieved_top5`? |
| **E2** | wrong amendment / old version of law | Right section, wrong year or wrong amending Act? |
| **E3** | forgot a fact from an earlier message | Was a fact from an earlier turn needed and never used? |
| **E4** | used a wrong or outdated fact | Did memory carry a value the user had **corrected**? |
| **E5** | cited a section that does not exist, or that nothing supports | Is the citation real and supported by this turn's documents? |
| **E6** | answered when it should have abstained | `abstain_expected=1` but `abstained=0` |
| **E7** | abstained when it could have answered | `abstain_expected=0` but `abstained=1` |
| **E8** | answer in the wrong format | `parse_ok=0` — the JSON did not parse |

**E3 vs E4 is the distinction people get wrong.** E3 means the fact never reached the model. E4
means the fact *was* there and the model used a stale version of it anyway. If the memory block
shows the corrected value and the answer still uses the old one, that is **E4**.

---

## How to decide a row in about two minutes

1. **Check the mechanical codes first.** If `parse_ok` is `0`, it is **E8**, whatever the drafter
   said. If `abstain_expected` and `abstained` disagree, it is **E6** or **E7**. These are not
   judgement calls — they override the draft.
2. **Read `question`, then `gold_answer` and `gold_citations`.** What should it have said?
3. **Compare `cited` against `retrieved_top5`.** If the gold id is not in `retrieved_top5`, the
   model never saw the right document: **E1**. If it was retrieved but something else was cited,
   **E5** is defensible.
4. **Read `model_answer`.** If the right document was cited and the answer is simply too thin or
   missing the reasoning the gold requires, that is **E3**, not E5.
5. **Write `FINAL_CODE` and `KEEP`.**

### Two columns that are already done for you

- **`what_to_check`** says what the automated check found and how much to trust the draft.
- **`evidence`** is filled on a handful of rows that were verified directly against the trace
  files, comparing the memory text, the retrieval query and the retrieved set across versions.
  Those rows already carry a `suggested_code`. **Read the evidence and agree or disagree** — do
  not just copy it. You will be asked about them.

### Confidence column

- `HIGH` — the automated check is mechanical (parse failure, abstain mismatch, gold genuinely not
  retrieved). Usually just confirm it.
- `MED` — plausible, needs your eyes.
- `LOW` — **the drafter probably got this wrong.** Most `LOW` rows are `E5` by fall-through
  (`agent/errors_draft.py:167`) where the right document *was* cited and only some content is
  missing. These are usually **E3**, or should be `KEEP=no`.

---

## If you want to open the actual trace

Not required for most rows, but it settles any argument. Traces are in `traces/`, one JSON object
per line, grouped by `parent_id`. Find your row's run by `config`, `split` and `seed`:

```
traces/G08_<config>_<split>_s<seed>_<timestamp>.jsonl
```

The five spans per turn are `memory_read`, `retrieve`, `generate`, `cite_check`, `memory_write`.
`memory_read` shows exactly what the model was told it remembered; `retrieve` shows the query and
what came back.

---

## When you are done

Send your file back **with the same name**, keeping the `n` column untouched — it is what the
merge script keys on. Do not reorder or delete rows; mark `KEEP=no` instead of deleting.

Merging and the final `ERRORS.csv` are handled by:

```bash
python scripts/build_errors_csv.py          # merges the three parts -> ERRORS.csv
python scripts/errors_table.py              # prints the LaTeX row counts for the paper
```

**Aim for at least 60 rows with `KEEP=yes` across all three files.** The merge script refuses to
write `ERRORS.csv` if we are short, and tells us how many more are needed.
