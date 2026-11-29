"""Runtime citation monitor (Step 4, item 2) - Group G08.

The agent calls check() in the cite_check node, after generation and before memory_write.
`allowed_ids` holds every document id the bot saw this turn (retrieved + memory).

We split ungrounded citations into two kinds, because they deserve different treatment:

  * invalid  - the id does not exist anywhere in the corpus (a hallucinated id such as
               "PPC-714"). There is never a reason to keep one.
  * unseen   - the id exists, but this turn never put it in front of the model. The model
               may still be right by luck, so whether to drop it is an empirical question.

Policy is chosen with QA_CITE_POLICY so the two can be compared on dev without editing
code (Step 4 asks us to make a choice and defend it in the report):

  none        pass everything through, report flags only      (the starter behaviour)
  flag        same as none, but label the turn as flagged
  invalid     drop invalid ids, keep unseen ids               (conservative)
  drop        drop invalid and unseen ids                     (default)
  block       drop both, and if that leaves no citation at all on a non-abstaining
              answer, convert the answer into an explicit "I am not sure"

Dropping can only help the citation-precision term: a citation that is not in the
corpus can never match a gold citation, so removing it raises precision and leaves
recall untouched. `block` is the only policy that can hurt, because a wrongly blocked
answer costs both accuracy and abstain-F1 - which is exactly why we measure it.
"""
from __future__ import annotations

import dataclasses
import os

POLICY = os.environ.get("QA_CITE_POLICY", "drop").strip().lower()

_NOT_SURE = ("I am not sure. The documents I was given do not support a citation for this "
             "answer, so I cannot confirm it.")


def check(answer, allowed_ids: set, corpus, policy: str | None = None) -> tuple:
    """The agent calls this with three arguments. `policy` is only used by agent/cite_ab.py,
    which replays stored answers under every policy to choose the default."""
    allowed_base = {a.split("@")[0] for a in allowed_ids}

    invalid, unseen = [], []
    for c in answer.citations:
        if not corpus.exists(c):
            invalid.append(c)
        elif c not in allowed_ids and c.split("@")[0] not in allowed_base:
            unseen.append(c)
    ungrounded = invalid + unseen

    policy = (policy or POLICY or "").strip().lower()
    if policy not in ("none", "flag", "invalid", "drop", "block"):
        policy = "drop"
    removed: list = []
    action = "none"

    if ungrounded:
        if policy == "none":
            action = "none"
        elif policy == "flag":
            action = "flagged"
        else:
            removed = list(invalid) if policy == "invalid" else list(ungrounded)
            action = "dropped" if removed else "flagged"

    kept = [c for c in answer.citations if c not in removed]
    if removed:
        answer = dataclasses.replace(answer, citations=kept)

    blocked = False
    if policy == "block" and answer.citations == [] and not answer.abstain and ungrounded:
        answer = dataclasses.replace(answer, answer=_NOT_SURE, abstain=True)
        action, blocked = "blocked", True

    flags = {
        "ungrounded": ungrounded,
        "n_ungrounded": len(ungrounded),
        "invalid_ids": invalid,          # not in the corpus at all -> error code E5
        "unseen_ids": unseen,            # real section, but not retrieved this turn
        "dropped": removed,
        "n_citations_in": len(kept) + len(removed),
        "n_citations_out": len(answer.citations),
        "blocked": blocked,
        "policy": policy,
        "action": action,
    }
    return answer, flags
