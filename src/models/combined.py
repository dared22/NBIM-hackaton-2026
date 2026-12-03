"""models.combined: shared per-year feature assembly for the hybrid RAG pipeline."""

import csv
from dataclasses import dataclass, field

from src import data as paths
from src.evidence import judge as jg
from src.models import history as bm
from src.models import scoring as logistic
from src.rules import policy

COMPONENTS = paths.COMPONENTS
FIRST = 2021  # first year with saved upstream component scores


def load_components(year):
    """Exported upstream scores for one year, by (meeting, item). No votes in this file."""
    with open(COMPONENTS.format(year=year), encoding="utf-8", newline="") as f:
        return {(r["meeting_id"], r["item_no"]): r for r in csv.DictReader(f)}


@dataclass
class RunState:
    """Memoized inputs owned by one prediction invocation."""

    judges: dict = field(default_factory=jg.load_cache)
    facts: dict = field(default_factory=policy.load_facts)


def judge_answer(row, director, state=None):
    """The US director judge model's cached answer ({"p", "rule", "reason"}), or None."""
    if not director:
        return None
    state = RunState() if state is None else state
    question = jg.director_state(row, director)
    return (
        state.judges.get(jg.state_key(f"{row['meeting_id']}-{row['item_no']}", question))
        if question
        else None
    )


def judge_probability(row, director, state):
    answer = judge_answer(row, director, state)
    return answer["p"] if answer else None


def inputs_for(row, comp, director, worded, judge_p=None):
    """The inputs for one proposal. `row` must carry the history model's probability in row["p"]."""
    board_against = row["mgmt_rec"] == "MOT"
    jev_p, second_p = float(comp["jev_p_mot"]), float(comp["triage_p"])
    if board_against:  # NBIM voting FOR is then the vote against the board
        jev_p, second_p = 1 - jev_p, 1 - second_p
        jev_against = comp["jev_vote"] == "FOR"
    else:
        jev_against = comp["jev_vote"] in ("MOT", "AVSTÅ")
    return [
        logistic.logit(row["p"], epsilon=1e-3),
        logistic.logit(second_p, epsilon=1e-3),
        logistic.logit(jev_p, epsilon=1e-3),
        float(jev_against),
        float(bool(director and director["signals"])),
        float(bool(director and director["acts_alone"])),
        float(bool(worded)),
        logistic.logit(judge_p, epsilon=1e-3) if judge_p is not None else 0.0,
        float(judge_p is not None),
    ]


def year_data(rows, year, directors, worded, state):
    """Every proposal of one year with its inputs, scored by a history model fitted on earlier years."""
    _, test, hist_w, hist_thr = bm.run_year(rows, year)
    comp = load_components(year)
    out = []
    for r in test:
        k = (r["meeting_id"], r["item_no"])
        if k in comp:
            r["comp"], r["hist_thr"], r["hist_w"] = comp[k], hist_thr, hist_w
            r["director"], r["worded"] = directors.get(k), worded.get(k)
            r["country_fact"] = policy.signal_for(r, state.facts)
            r["judge_p"] = judge_probability(r, r["director"], state)
            r["xc"] = inputs_for(r, comp[k], r["director"], r["worded"], r["judge_p"])
            out.append(r)
    return out


def training_years(year):
    """The years a fit for `year` may learn from: every year with saved components before it."""
    return list(range(FIRST, year))
