"""Builds contrib/G08.jsonl (Step 1). Run from the repo root: python scripts/build_contrib_G08.py
Every quote was copied from harness/corpus and checked by harness.validate_sessions."""
import json

G = "G08"


def gold(answer, kws, cites, ev, mem=False, dep=(), abstain=False):
    return {"answer": answer, "answer_keywords": kws, "citations": cites, "exact_version": False,
            "abstain": abstain, "memory_dependent": mem, "depends_on_turns": list(dep), "as_of": None,
            "evidence": [{"doc_id": d, "quote": q} for d, q in ev]}


def sess(sid, typ, turns):
    return {"session_id": f"{G}-{sid}", "type": typ, "author": G,
            "turns": [{"user": u, "gold": g} for u, g in turns]}


ABSTAIN = dict(kws=[], cites=[], ev=[], abstain=True)

S = [
    # ---------------- T1: statute questions (applied, not "which section deals with <title>")
    sess("T1-01", "T1", [
        ("My uncle promised me orally that he would give me Rs. 500,000 as a gift, and he asked for nothing "
         "in return. Now he has changed his mind. Under the Contract Act, 1872, is an agreement like this "
         "enforceable, and which section says so?",
         gold("No. Under section 25 of the Contract Act, 1872 an agreement made without consideration is void, "
              "unless one of the listed exceptions applies (for example, it is in writing and registered and made "
              "out of natural love and affection between near relatives). An oral promise of a gift for nothing in "
              "return is a void agreement.",
              ["25", "void|not enforceable|unenforceable"], ["CA-25"],
              [("CA-25", "An agreement made without consideration is void, unless"),
               ("CA-25", "A promises, for no consideration, to give to B Rs. 1,000. This is a void agreement.")])),
    ]),
    sess("T1-02", "T1", [
        ("My neighbour keeps dumping construction rubble on my empty plot, and money damages would not really "
         "fix the problem. Under the Specific Relief Act, 1877, which section lets a court grant a perpetual "
         "injunction to stop someone invading my property, and does inadequate money compensation count as a ground?",
         gold("Section 54 of the Specific Relief Act, 1877. A perpetual injunction may be granted when the defendant "
              "invades or threatens to invade the plaintiff's right to or enjoyment of property, including where "
              "pecuniary compensation would not afford adequate relief.",
              ["54", "compensation|damages|adequate"], ["SRA-54"],
              [("SRA-54", "a perpetual injunction may be granted to prevent the breach of an obligation existing in favour of the applicant"),
               ("SRA-54", "where the invasion is such that pecuniary compensation would not afford adequate relief")])),
    ]),
    # ---------------- T2: judgment questions (outcome AND reason / key fact, not outcome alone)
    sess("T2-01", "T2", [
        ("In Safdar Baig v. The State & others (Criminal Acquittal Appeal No. 443 of 2017), decided by the "
         "Sindh High Court at Karachi on 5 April 2019, what did the High Court decide, and how did it describe "
         "the dispute between the parties?",
         gold("The Sindh High Court dismissed the criminal acquittal appeal and upheld the acquittal, agreeing with "
              "the trial court that the dispute between the parties was of a civil nature which had been converted "
              "into criminal proceedings.",
              ["dismissed|rejected", "civil"], ["SHC-137333"],
              [("SHC-137333", "instant Criminal Acquittal Appeal is dismissed"),
               ("SHC-137333", "the dispute between the parties was of civil nature which was converted into criminal proceedings")])),
    ]),
    sess("T2-02", "T2", [
        ("In Asif Raza & another v. Aijaz Munir (Civil Revision Application No. 79 of 2018), decided by the "
         "Sindh High Court at Karachi on 30 May 2019, by how many days was the first civil appeal time-barred, "
         "and what happened to the request to condone the delay?",
         gold("The first civil appeal was barred by 74 days. The High Court dismissed the application under section 5 "
              "of the Limitation Act, 1908 for condonation of delay, and the revision application was dismissed.",
              ["74", "dismissed|rejected|refused|declined"], ["SHC-139055"],
              [("SHC-139055", "the appeal preferred against the judgment and decree passed by the trial Court was clearly barred by 74 days"),
               ("SHC-139055", "the application under Section 5 of the Limitation Act, 1908 is dismissed")])),
    ]),
    # ---------------- T3: multi-turn; key facts 3+ turns before the question, outside the 2-turn window
    sess("T3-01", "T3", [  # includes a CORRECTION of an earlier fact (time of day) that changes the answer
        ("On 14 August 2025, at around 3 in the afternoon, someone broke into my house in Gulshan-e-Iqbal, "
         "Karachi by forcing open the kitchen window, and committed theft of my laptop and some cash.", None),
        ("My neighbour's CCTV camera may have recorded part of it.", None),
        ("Sorry, I gave you the wrong time earlier. It happened at 3 at night, around 3 a.m., not in the "
         "afternoon. We were all asleep.", None),
        ("The police have not come to the house yet.", None),
        ("My insurance company is also asking me for a written report.", None),
        ("Taking the corrected time into account, which section of the Pakistan Penal Code, 1860 punishes the "
         "house-breaking I described, and what is the longest imprisonment it allows given why he broke in?",
         gold("Because the house-breaking happened at night (after sunset and before sunrise) in order to commit "
              "theft, section 457 of the Pakistan Penal Code, 1860 applies; where the intended offence is theft the "
              "imprisonment may extend to fourteen years, and the offender is also liable to fine.",
              ["457", "fourteen|14 years"], ["PPC-457"],
              [("PPC-457", "if the offence intended to be committed is theft, the term of the imprisonment may be extended to fourteen years"),
               ("PPC-446", "Whoever commits house breaking after sunset and before sunrise")],
              mem=True, dep=(1, 3))),
    ]),
    sess("T3-02", "T3", [  # the decisive fact is the party's role (servant entrusted with cash) from turn 1
        ("I run a cloth shop in Hyderabad. Imran has been employed as a clerk at my counter for three years, "
         "and I entrusted him with the day's cash so he could deposit it in the shop's bank account.", None),
        ("On 20 May 2025 I compared the bank statements and found he had kept about Rs. 350,000 for himself "
         "instead of depositing it. It is a complete breach of the trust I placed in him.", None),
        ("He has stopped coming to work and does not answer my calls.", None),
        ("My brother says I should just forget about the money.", None),
        ("I still have the deposit slips and the cash register book.", None),
        ("Considering his position in my shop that I described at the start, which section of the Pakistan "
         "Penal Code, 1860 applies to what he did, and what is the maximum prison term?",
         gold("Section 408 of the Pakistan Penal Code, 1860 (criminal breach of trust by clerk or servant) applies, "
              "because he was employed as a servant and entrusted with the cash in that capacity. The punishment is "
              "imprisonment of either description which may extend to seven years, and fine.",
              ["408", "seven|7 years"], ["PPC-408"],
              [("PPC-408", "Whoever, being a clerk or servant or employed as a clerk or servant, and being in any manner entrusted in such capacity with property"),
               ("PPC-408", "shall be punished with imprisonment of either description for a term which may extend to seven years")],
              mem=True, dep=(1, 2))),
    ]),
    # ---------------- T4: amendment history; section named only in turn 1
    sess("T4-01", "T4", [
        ("I am writing a short research note on section 460 of the Pakistan Penal Code, 1860, about persons "
         "jointly concerned in house-breaking by night when one of them causes qatl or hurt.", None),
        ("My supervisor at the legal aid clinic will review it next week.", None),
        ("She prefers answers that quote the official text.", None),
        ("I am also collecting a few Sindh High Court cases for the appendix.", None),
        ("Coming back to the provision I am writing on: was its current wording put in by a later law? "
         "Name that law and the year.",
         gold("Yes. Section 460 of the Pakistan Penal Code, 1860 was substituted by Act II of 1997, ss. 8 & 9.",
              ["1997"], ["PPC-460"],
              [("PPC-460", "Subs. by Act II of 1997, ss. 8 & 9.")],
              mem=True, dep=(1,))),
    ]),
    sess("T4-02", "T4", [  # a distractor section (with a different amendment year) is named in turn 2
        ("For my contract law moot I have been given section 54 of the Contract Act, 1872, on reciprocal "
         "promises where one promise has to be performed first.", None),
        ("My teammate has section 81 of the Transfer of Property Act, 1882, on marshalling securities.", None),
        ("The moot problem is about a builder who never received the scaffolding he was promised.", None),
        ("Our coach wants every point backed by the statute text.", None),
        ("Looking only at my section, not my teammate's: has it been amended, and which law made the change "
         "in which year?",
         gold("Yes. Section 54 of the Contract Act, 1872 was amended by substitution under the Federal Laws "
              "(Revision and Declaration) Ordinance, 1981 (XXVII of 1981), s. 3 and 2nd Sch.",
              ["1981"], ["CA-54"],
              [("CA-54", "Subs. by the Federal Laws (Revision and Declaration) Ordinance, 1981 (XXVII of 1981), s. 3 and 2nd Sch.")],
              mem=True, dep=(1,))),
    ]),
    # ---------------- T5: must abstain
    sess("T5-01", "T5", [  # law outside the corpus (Sindh Rented Premises Ordinance is not provided)
        ("I rent a two-bedroom flat in Clifton, Karachi. My tenancy started on 1 January 2024.", None),
        ("My landlord has told me the rent will go up by 25 percent from next month.", None),
        ("Under the Sindh Rented Premises Ordinance, 1979, what is the maximum rent increase a landlord in "
         "Karachi can impose each year?",
         gold("I am not sure. The documents provided do not include the Sindh Rented Premises Ordinance, 1979, "
              "and no provided provision sets a cap on annual rent increases.", **ABSTAIN)),
    ]),
    sess("T5-02", "T5", [  # false premise: the Specific Relief Act, 1877 has no section 58
        ("My lawyer says section 58 of the Specific Relief Act, 1877 lets me claim punitive damages from a "
         "builder who delayed handing over my flat by two years. What exactly does section 58 provide?",
         gold("I am not sure. The documents provided do not contain a section 58 of the Specific Relief Act, 1877, "
              "so I cannot confirm what it provides.", **ABSTAIN)),
    ]),
]

with open("contrib/G08.jsonl", "w", encoding="utf-8", newline="\n") as f:
    for s in S:
        f.write(json.dumps(s, ensure_ascii=False) + "\n")
print(f"wrote {len(S)} sessions")
