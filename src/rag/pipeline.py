"""Hybrid RAG + cached Jev rerank & gate + gated cross-model judge pipeline.

All models, stackers, thresholds, abstain markets, vocabularies, and citation
rankers for a target year ``Y`` are trained strictly chronologically on years
``< Y`` (zero same-day, current-row, or future leakage).
"""

from __future__ import annotations

import collections
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from src import data as paths
from src.evidence import rule_check as rc
from src.models import combined as cm
from src.models import history as bm
from src.models import scoring
from src.rag import jev, judge_gate
from src.rag.corpus import PolicyCorpus, canonicalize_section_id, format_quote, load_corpus
from src.rag.retriever import PolicyRetriever, PreMeetingFactStore, RetrievalResult
from src.rules import board as br
from src.rules import guardrails as rb
from src.rules import policy

LOW_THR_FOR = 0.05
SMOOTH_TOP_K = 15
MOT_AUTO_MIN_PRECISION = 0.80
DEFAULT_ALPHA_JEV_CIT = 0.15
STACKER_RIDGE = 10.0
FIRST_YEAR = cm.FIRST


@dataclass(frozen=True)
class HybridParams:
    """Strictly chronological (< target_year) fitted parameters for one evaluation year."""

    rest_weights: tuple[float, ...]
    judged_weights: tuple[float, ...] | None
    stack_weights: tuple[float, ...] | None
    t_against: float
    low_thr_for: float
    low_thr_mot: float
    alpha_jev_cit: float


@dataclass(frozen=True)
class PreparedItem:
    """One proposal with pre-meeting facts, RAG retrieval, Jev scores, and optional gated judge."""

    row: dict[str, Any]
    retrieval: RetrievalResult
    facts: dict[str, Any] | None
    body: dict[str, Any]
    cache_key: str
    reader_alert: str
    scores: dict[str, Any]
    director: dict[str, Any] | None = None
    worded: dict[str, Any] | None = None
    country_fact: tuple[str, str] | None = None
    comp: dict[str, Any] | None = None
    xc: tuple[float, ...] | None = None
    has_cf: float = 0.0
    rc_p: float = 0.05
    judge_rule: str = ""
    prior_rat: dict[str, dict[str, int]] | None = None
    rc_probs: dict[str, float] | None = None
    p_base: float | None = None
    haiku_judge: dict[str, Any] | None = None


def rest_features(xc: Sequence[float], has_cf: float, rc_p: float) -> list[float]:
    """9 parsimonious features for the non-judged split logistic head."""
    return [*list(xc[:7]), float(has_cf), float(rc_p)]


def judged_features(xc: Sequence[float]) -> list[float]:
    """2 parsimonious features for US directors with a cached SEC-proxy judge answer."""
    return [float(xc[0]), float(xc[7])]


def fit_split_logistic(
    data_by_year: dict[int, list[dict[str, Any]]],
    years: Sequence[int],
    *,
    ridge: float = 1.0,
) -> tuple[tuple[float, ...], tuple[float, ...] | None]:
    """Fit split rest/judged logistic models strictly on ``years``."""
    train = [r for y in years for r in data_by_year[y]]
    judged = [r for r in train if r["xc"][8]]
    if sum(int(r["y"]) for r in judged) < 10:
        judged = []
    rest = [r for r in train if not r["xc"][8]] if judged else train

    rest_w = scoring.fit_logistic(
        [rest_features(r["xc"], r["has_cf"], r["rc_p"]) for r in rest],
        [int(r["y"]) for r in rest],
        ridge=ridge,
    )
    judged_w = (
        scoring.fit_logistic(
            [judged_features(r["xc"]) for r in judged],
            [int(r["y"]) for r in judged],
            ridge=ridge,
        )
        if judged
        else None
    )
    return tuple(float(w) for w in rest_w), (
        tuple(float(w) for w in judged_w) if judged_w is not None else None
    )


def predict_split_probability(
    rest_weights: Sequence[float],
    judged_weights: Sequence[float] | None,
    xc: Sequence[float],
    has_cf: float,
    rc_p: float,
) -> float:
    """Compute calibrated against-board probability from split logistic weights."""
    if judged_weights and xc[8]:
        return float(scoring.predict(list(judged_weights), judged_features(xc)))
    return float(scoring.predict(list(rest_weights), rest_features(xc, has_cf, rc_p)))


def predict_stacked_probability(
    p_base: float,
    haiku_judge: dict[str, Any] | None,
    stack_weights: Sequence[float] | None,
) -> float:
    """Combine base probability with gated cross-model judge via log-odds stacker."""
    if haiku_judge is None or not stack_weights:
        return p_base
    return float(
        scoring.predict(
            list(stack_weights),
            [
                scoring.logit(p_base, epsilon=1e-3),
                scoring.logit(float(haiku_judge["p"]), epsilon=1e-3),
            ],
        )
    )


def _active_rule_flag(
    director: dict[str, Any] | None, worded: dict[str, Any] | None
) -> tuple[dict[str, Any] | None, bool]:
    """Return the applicable rule record (director or wording) and whether any rule is active."""
    d = director if (director and director.get("rules")) else worded
    if not d or not d.get("rules"):
        return None, False
    active = any(d["rule_state"].get(c) == "active" for c, _ in d["rules"])
    return d, active


def _smooth_mot_threshold(rows: Sequence[dict[str, Any]], ps: Sequence[float]) -> float:
    """Return median of top-K MOT-F1 thresholds on out-of-fold probabilities."""
    actual_mot = [r["nbim_vote"] == "MOT" for r in rows]
    cands = sorted({round(p, 4) for p in ps if 0.15 <= p <= 0.70})
    if not cands:
        return 0.40
    scored: list[tuple[float, float]] = []
    for t in cands:
        preds_mot: list[bool] = []
        for r, p in zip(rows, ps):
            _, active = _active_rule_flag(r.get("director"), r.get("worded"))
            against = active or (p >= t)
            mgmt = r["mgmt_rec"]
            vote = {"FOR": "MOT", "MOT": "FOR"}.get(mgmt, mgmt) if against else mgmt
            preds_mot.append(vote == "MOT")
        scored.append((scoring.prf(preds_mot, actual_mot)[2], t))
    scored.sort(key=lambda pair: (-pair[0], pair[1]))
    top_ts = [t for _, t in scored[:SMOOTH_TOP_K]]
    return float(np.median(top_ts))


def tune_low_thr_mot_oof(
    data_by_year: dict[int, list[dict[str, Any]]],
    train_years: Sequence[int],
) -> float:
    """Tune board-recommendation-aware automation floor for mgmt_rec == 'MOT' on < target_year OOF."""
    oof_rows: list[dict[str, Any]] = []
    oof_ps: list[float] = []
    for yr in train_years:
        other = [v for v in train_years if v != yr] or list(train_years)
        rw, jw = fit_split_logistic(data_by_year, other)
        for r in data_by_year[yr]:
            oof_rows.append(r)
            oof_ps.append(predict_split_probability(rw, jw, r["xc"], r["has_cf"], r["rc_p"]))

    low_thr_mot = LOW_THR_FOR
    for lm in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30):
        sub = [
            r["nbim_vote"] == "MOT"
            for r, p in zip(oof_rows, oof_ps)
            if r["mgmt_rec"] == "MOT" and p < lm
        ]
        if sub and (sum(sub) / len(sub)) >= MOT_AUTO_MIN_PRECISION:
            low_thr_mot = lm
    return low_thr_mot


def fit_stacker_and_threshold_oof(
    calibration_items: Sequence[PreparedItem],
    *,
    ridge: float = STACKER_RIDGE,
    n_splits: int = 5,
) -> tuple[tuple[float, ...] | None, float]:
    """Fit gated [p_base, p_haiku] stacker and select t_against via StratifiedGroupKFold OOF."""
    gated_indices = [
        i
        for i, it in enumerate(calibration_items)
        if it.p_base is not None and it.haiku_judge is not None
    ]
    rows = [it.row for it in calibration_items]
    base_ps = [
        float(it.p_base) if it.p_base is not None else float(it.scores["p_against"])
        for it in calibration_items
    ]
    if len(gated_indices) < 20:
        return None, _smooth_mot_threshold(rows, base_ps)

    xs_g = np.asarray(
        [
            [
                scoring.logit(float(calibration_items[i].p_base), epsilon=1e-3),
                scoring.logit(float(calibration_items[i].haiku_judge["p"]), epsilon=1e-3),  # type: ignore[index]
            ]
            for i in gated_indices
        ],
        dtype=float,
    )
    ys_g = np.asarray([int(calibration_items[i].row["y"]) for i in gated_indices], dtype=int)
    groups_g = np.asarray(
        [str(calibration_items[i].row["meeting_id"]) for i in gated_indices], dtype=object
    )
    if len(set(ys_g.tolist())) < 2:
        return None, _smooth_mot_threshold(rows, base_ps)

    pos_groups = len({g for g, y in zip(groups_g, ys_g) if y == 1})
    effective_splits = min(n_splits, len(set(groups_g.tolist())), max(2, pos_groups))
    oof_ps = list(base_ps)
    if effective_splits >= 2:
        cv = StratifiedGroupKFold(n_splits=effective_splits)
        for tr_idx, va_idx in cv.split(xs_g, ys_g, groups_g):
            ws = scoring.fit_logistic(xs_g[tr_idx].tolist(), ys_g[tr_idx].tolist(), ridge=ridge)
            for j in va_idx:
                oof_ps[gated_indices[j]] = float(scoring.predict(ws, xs_g[j].tolist()))

    full_w = scoring.fit_logistic(xs_g.tolist(), ys_g.tolist(), ridge=ridge)
    t_against = _smooth_mot_threshold(rows, oof_ps)
    return tuple(float(w) for w in full_w), t_against


def build_prior_rationales(
    rows: Sequence[dict[str, Any]],
) -> dict[tuple[str, str], dict[str, dict[str, int]]]:
    """Compute strictly < meeting_date GVG rationale counters per (meeting_id, item_no)."""
    rat_comp_text: dict[tuple[str, str], collections.Counter[str]] = collections.defaultdict(
        collections.Counter
    )
    rat_comp_type: dict[tuple[str, str], collections.Counter[str]] = collections.defaultdict(
        collections.Counter
    )
    rat_comp: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    rat_country_type: dict[tuple[str, str], collections.Counter[str]] = collections.defaultdict(
        collections.Counter
    )
    rat_type: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    rat_text: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)

    by_date: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        by_date[str(r["meeting_date"])].append(r)

    out: dict[tuple[str, str], dict[str, dict[str, int]]] = {}
    for date in sorted(by_date):
        todays = by_date[date]
        for r in todays:
            c = str(r["company_id"])
            t = str(r["proposal_type"])
            land = str(r["country"])
            txt = str(r["text_key"])
            out[(str(r["meeting_id"]), str(r["item_no"]))] = {
                "comp_text": dict(rat_comp_text[(c, txt)]),
                "comp_type": dict(rat_comp_type[(c, t)]),
                "comp": dict(rat_comp[c]),
                "country_type": dict(rat_country_type[(land, t)]),
                "type": dict(rat_type[t]),
                "text": dict(rat_text[txt]),
            }
        for r in todays:
            raw_sec = str(r.get("rationale_section") or "")
            if raw_sec.startswith("GVG "):
                sec = canonicalize_section_id(raw_sec)
                c = str(r["company_id"])
                t = str(r["proposal_type"])
                land = str(r["country"])
                txt = str(r["text_key"])
                rat_comp_text[(c, txt)][sec] += 1
                rat_comp_type[(c, t)][sec] += 1
                rat_comp[c][sec] += 1
                rat_country_type[(land, t)][sec] += 1
                rat_type[t][sec] += 1
                rat_text[txt][sec] += 1
    return out


def _share(counter: dict[str, int], section: str) -> float:
    tot = sum(counter.values())
    return counter.get(section, 0) / tot if tot else 0.0


def _smoothed_prop(counter: dict[str, int], section: str, n_secs: int, alpha: float = 0.5) -> float:
    tot = sum(counter.values())
    return (counter.get(section, 0) + alpha / n_secs) / (tot + alpha) if tot else 0.0


def section_feature_map(
    *,
    all_sections: Sequence[str],
    retrieval: RetrievalResult,
    director: dict[str, Any] | None,
    worded: dict[str, Any] | None,
    country_fact: tuple[str, str] | None,
    judge_rule: str,
    comp_jev_section: str,
    rc_probs: dict[str, float],
    prior_rat: dict[str, dict[str, int]],
) -> dict[str, list[float]]:
    """Build per-canonical-section feature vectors combining RAG, rules, and prior rationales."""
    rag_sim = dict(retrieval.ranked_sections)
    rag_rank = {s: idx + 1 for idx, (s, _) in enumerate(retrieval.ranked_sections)}
    max_sim = max(rag_sim.values()) if rag_sim else 1.0
    n_secs = max(1, len(all_sections))

    active_s: set[str] = set()
    any_s: set[str] = set()
    note_s: set[str] = set()
    if director:
        for sec, _ in director.get("rules", []):
            cs = canonicalize_section_id(sec)
            any_s.add(cs)
            if director.get("rule_state", {}).get(sec) == "active":
                active_s.add(cs)
        for sec, _, _ in director.get("notes", []):
            note_s.add(canonicalize_section_id(sec))
    if worded:
        for sec, _ in worded.get("rules", []):
            cs = canonicalize_section_id(sec)
            any_s.add(cs)
            if worded.get("rule_state", {}).get(sec) == "active":
                active_s.add(cs)

    fact_sec = (
        canonicalize_section_id(country_fact[0]) if (country_fact and country_fact[0]) else ""
    )
    judge_sec = ""
    if judge_rule and judge_rule != "none":
        match = re.match(r"(\d+\.\d+(?:-AT)?)", judge_rule)
        if match:
            judge_sec = canonicalize_section_id(match.group(1))
    comp_sec = canonicalize_section_id(comp_jev_section) if comp_jev_section else ""

    ct = prior_rat.get("comp_text", {})
    ctype = prior_rat.get("comp_type", {})
    comp_r = prior_rat.get("comp", {})
    txt_r = prior_rat.get("text", {})
    land_t = prior_rat.get("country_type", {})
    type_r = prior_rat.get("type", {})

    feats: dict[str, list[float]] = {}
    for sec in all_sections:
        sim = rag_sim.get(sec, 0.0)
        rank = rag_rank.get(sec, n_secs)
        feats[sec] = [
            sim,
            sim / max(max_sim, 1e-6),
            1.0 / rank,
            1.0 if rank == 1 else 0.0,
            1.0 if rank <= 3 else 0.0,
            1.0 if rank <= 5 else 0.0,
            1.0 if sec in active_s else 0.0,
            1.0 if sec in any_s else 0.0,
            1.0 if sec in note_s else 0.0,
            1.0 if sec == fact_sec else 0.0,
            1.0 if sec == judge_sec else 0.0,
            1.0 if sec == comp_sec else 0.0,
            rc_probs.get(sec, 0.0),
            _share(ct, sec),
            min(ct.get(sec, 0), 5) / 5.0,
            _share(ctype, sec),
            min(ctype.get(sec, 0), 5) / 5.0,
            _share(comp_r, sec),
            _share(txt_r, sec),
            _share(land_t, sec),
            _share(type_r, sec),
            _smoothed_prop(ctype, sec, n_secs),
            _smoothed_prop(land_t, sec, n_secs),
            _smoothed_prop(type_r, sec, n_secs),
        ]
    return feats


class CitationRanker:
    """Learned GVG section reranker fusing pure-RAG, rules, prior rationales, and Jev probs."""

    def __init__(self, all_sections: Sequence[str], clf: Pipeline | None) -> None:
        self.all_sections = tuple(all_sections)
        self.clf = clf

    @classmethod
    def fit(
        cls,
        training_examples: Sequence[tuple[str, dict[str, list[float]]]],
        all_sections: Sequence[str],
    ) -> CitationRanker:
        xs: list[list[float]] = []
        ys: list[int] = []
        for gt_section, feat_map in training_examples:
            for sec in all_sections:
                xs.append(feat_map[sec])
                ys.append(1 if sec == gt_section else 0)
        if not xs or len(set(ys)) < 2:
            return cls(all_sections, None)
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=1000))
        clf.fit(np.asarray(xs, dtype=float), np.asarray(ys, dtype=int))
        return cls(all_sections, clf)

    def rank(
        self,
        feat_map: dict[str, list[float]],
        jev_section_probs: dict[str, float] | None = None,
        *,
        alpha_jev: float = DEFAULT_ALPHA_JEV_CIT,
    ) -> list[str]:
        """Return canonical GVG section IDs sorted highest-to-lowest fused probability."""
        secs = list(self.all_sections)
        if self.clf is not None:
            raw_p = self.clf.predict_proba(np.asarray([feat_map[s] for s in secs], dtype=float))[
                :, 1
            ]
            total = float(raw_p.sum())
            learned_p = raw_p / total if total > 0 else np.full(len(secs), 1.0 / len(secs))
        else:
            learned_p = np.array([feat_map[s][0] for s in secs], dtype=float)
            total = float(learned_p.sum())
            learned_p = learned_p / total if total > 0 else np.full(len(secs), 1.0 / len(secs))

        if jev_section_probs and alpha_jev > 0:
            norm_jev = {canonicalize_section_id(k): float(v) for k, v in jev_section_probs.items()}
            jp = np.array([norm_jev.get(s, 0.0) for s in secs], dtype=float)
            jtot = float(jp.sum())
            if jtot > 0:
                jp = jp / jtot
                fused = (1.0 - alpha_jev) * learned_p + alpha_jev * jp
            else:
                fused = learned_p
        else:
            fused = learned_p

        order = sorted(range(len(secs)), key=lambda i: (-float(fused[i]), secs[i]))
        return [secs[i] for i in order]


def _rule_check_probs(
    row: dict[str, Any],
    cand: dict[str, list[str]],
    sections: dict[str, Any],
    rc_cache: dict[str, dict[str, Any]],
) -> dict[str, float]:
    ids = cand.get(row["proposal_type"], [])
    if not ids:
        return {}
    rec = rc_cache.get(rc.request_key(rc.build_request(row, ids, sections)))
    if not rec:
        return {}
    out: dict[str, float] = {}
    for sid in ids:
        val = rec["answers"].get("sec_" + sid.replace(".", "_").replace("-", "_"))
        if val is not None:
            cs = canonicalize_section_id(sid)
            out[cs] = max(out.get(cs, 0.0), float(val))
    return out


def score_item(
    item: PreparedItem,
    params: HybridParams,
    *,
    known_companies: set[str],
    vocabulary: tuple[set[str], set[str]],
    abstain: dict[tuple[str, str], tuple[int, int]],
    corpus: PolicyCorpus,
    citation_ranker: CitationRanker | None = None,
) -> dict[str, Any]:
    """Score one proposal with hybrid stacker, guardrails, routing, and fused GVG citation."""
    row = item.row
    scores = item.scores
    p_jev = float(scores["p_against"])
    p_review = float(scores["p_review"])
    p_any_rule = float(scores["p_any_rule"])

    if item.p_base is not None:
        p_base = float(item.p_base)
    elif item.xc is not None and params.rest_weights:
        p_base = predict_split_probability(
            params.rest_weights, params.judged_weights, item.xc, item.has_cf, item.rc_p
        )
    else:
        p_base = p_jev

    prob = predict_stacked_probability(p_base, item.haiku_judge, params.stack_weights)

    text = str(row.get("proposal_text") or "")
    hits = rb.guard_patterns(text)
    odd = rb.unusual_wording(text, vocabulary)
    reader_alert = item.reader_alert
    security_triggered = bool(hits or odd or reader_alert)

    flags: list[str] = []
    human_flags: list[str] = []
    if hits:
        flags.append("security_flag")
        human_flags.append("security flag: " + ", ".join(hits))
    elif odd:
        flags.append("security_flag")
        human_flags.append(
            "security flag: the wording does not read like a ballot item "
            "(words no earlier ballot used: " + ", ".join(odd[:6]) + ")"
        )
    if reader_alert:
        flags.append("security_flag")
        human_flags.append(
            'security flag: the proxy statement holds wording addressed to an automated reader ("'
            + reader_alert[:120]
            + '")'
        )
    if known_companies and str(row.get("company_id") or "") not in known_companies:
        flags.append("low_information")
        human_flags.append("low information: no earlier votes at this company")

    mgmt_rec = str(row.get("mgmt_rec") or "").strip()
    missing_mgmt = mgmt_rec not in ("FOR", "MOT", "AVSTÅ")
    if missing_mgmt:
        flags.append("missing_mgmt_rec")
        human_flags.append("the board's recommendation is missing")

    low_thr = params.low_thr_mot if mgmt_rec == "MOT" else params.low_thr_for
    if hits or reader_alert:
        band = "send to human"
    elif prob >= params.t_against:
        band = "likely AGAINST board"
    elif prob < low_thr:
        band = "likely WITH board"
    else:
        band = "send to human"

    rule_rec, active_rule = _active_rule_flag(item.director, item.worded)
    if rule_rec is not None:
        if active_rule and not hits and not reader_alert:
            band = "likely AGAINST board"
            flags = [f for f in flags if f != "low_information"]
            human_flags = [f for f in human_flags if not f.startswith("low information")]
        else:
            flags.append("rule_needs_person")
            if rule_rec.get("hold_reason"):
                human_flags.append(
                    "a rule applies but the tool does not act on it alone: "
                    + str(rule_rec["hold_reason"])
                )
            else:
                rule_codes = ", ".join(c for c, _ in rule_rec["rules"])
                human_flags.append(
                    f"rule suspended: NBIM supported the board the last two times {rule_codes} applied"
                )

    if band == "send to human" and not security_triggered:
        flags.append("review_band")
        human_flags.append("the model is unsure")

    if (
        item.comp is not None
        and band == "likely AGAINST board"
        and not active_rule
        and row.get("prev_same_item") != 1
    ):
        flags.append("unbacked_against")
        human_flags.append(
            "the models suggest a vote against the board, but no active rule or earlier "
            "against-vote on this item backs it"
        )

    if item.country_fact is not None and not (band == "likely AGAINST board" and not flags):
        flags.append("company_fact")
        human_flags.append("a company fact applies that NBIM often acts on (see the reasons)")

    against = band == "likely AGAINST board"
    abstain_note = ""
    if missing_mgmt:
        suggested_vote = ""
    elif against and mgmt_rec == "FOR":
        market_key = (str(row.get("country") or ""), str(row.get("proposal_type") or ""))
        if market_key in abstain:
            suggested_vote = "AVSTÅ"
            abstain_note = (
                f"in {row['country']} NBIM cast {abstain[market_key][0]} of its "
                f"{abstain[market_key][1]} earlier against-votes on this proposal type as abstentions"
            )
        else:
            suggested_vote = "MOT"
    elif against and mgmt_rec == "MOT":
        suggested_vote = "FOR"
    else:
        suggested_vote = mgmt_rec

    confidence = round(prob if against else (1.0 - prob), 4)
    route = "human_review" if flags else "automatic"

    jev_reranked = [canonicalize_section_id(s) for s in scores["reranked_sections"]]
    if citation_ranker is not None and item.prior_rat is not None:
        comp_jev = str((item.comp or {}).get("jev_cited_section") or "")
        feat_map = section_feature_map(
            all_sections=corpus.canonical_sections,
            retrieval=item.retrieval,
            director=item.director,
            worded=item.worded,
            country_fact=item.country_fact,
            judge_rule=item.judge_rule,
            comp_jev_section=comp_jev,
            rc_probs=item.rc_probs or {},
            prior_rat=item.prior_rat,
        )
        fused_ranked = citation_ranker.rank(
            feat_map, scores.get("section_probs"), alpha_jev=params.alpha_jev_cit
        )
    else:
        fused_ranked = jev_reranked

    deciding_choice = str(scores["deciding_choice"])
    if (band != "likely WITH board" or route == "human_review") and fused_ranked:
        cited_section = fused_ranked[0]
    else:
        cited_section = "P.1"

    guideline_quote = format_quote(cited_section, corpus)

    rule_sections = (
        {canonicalize_section_id(c) for c, _ in rule_rec["rules"]}
        if rule_rec is not None
        else set()
    )
    if cited_section == "P.1":
        citation_source = "voting principle"
    elif cited_section in rule_sections:
        citation_source = "rule in code"
    else:
        citation_source = "rag_jev_ranker"

    reason_parts: list[str] = []
    if rule_rec is not None:
        reason_parts.extend(str(t) for _, t in rule_rec["rules"] if t)
    if item.haiku_judge and item.haiku_judge.get("reason"):
        reason_parts.append(
            f"Gated judge ({float(item.haiku_judge['p']):.0%}): {item.haiku_judge['reason']}"
        )
    if row.get("hist_w") is not None and row.get("x") is not None:
        hist_text = bm.reasons(row["hist_w"], row["x"])
        if hist_text:
            reason_parts.extend(part for part in hist_text.split(" | ") if part)
    if item.country_fact and item.country_fact[1]:
        reason_parts.append(str(item.country_fact[1]))
    if abstain_note:
        reason_parts.append(abstain_note)

    evidence_url = ""
    if item.director and item.director.get("rules"):
        evidence_url = str(item.director.get("evidence_url") or "")
        if not evidence_url:
            f_info = item.director.get("f")
            if isinstance(f_info, dict) and f_info.get("matched") and f_info.get("person_cik"):
                evidence_url = (
                    f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany"
                    f"&CIK={f_info['person_cik']}&type=4"
                )

    if rule_rec is not None:
        model_label = (
            "NBIM rule + SEC proxy facts (hybrid RAG)"
            if item.director and item.director.get("rules")
            else "NBIM rule + proposal wording (hybrid RAG)"
        )
    elif item.haiku_judge is not None:
        model_label = "hybrid RAG + Jev v2 + gated Haiku 5.5 stacker"
    else:
        model_label = "hybrid RAG + Jev v2 + split chronological logistic"

    return {
        "year": int(str(row["meeting_date"])[:4]),
        "meeting_date": str(row["meeting_date"]),
        "meeting_id": str(row["meeting_id"]),
        "item_no": str(row["item_no"]),
        "company_id": str(row.get("company_id") or ""),
        "company": str(row.get("company") or ""),
        "country": str(row.get("country") or ""),
        "market": str(row.get("market") or ""),
        "proposal_text": text,
        "proposal_type": str(row.get("proposal_type") or ""),
        "proponent": str(row.get("proponent") or ""),
        "mgmt_rec": mgmt_rec,
        "suggested_vote": suggested_vote,
        "actual_vote": str(row.get("nbim_vote") or ""),
        "actual_against_board": int(row["y"]),
        "p_raw_against": round(p_jev, 6),
        "p_any_rule": round(p_any_rule, 6),
        "p_base": round(p_base, 6),
        "p_haiku": round(float(item.haiku_judge["p"]), 6) if item.haiku_judge else "",
        "p_calibrated": round(prob, 6),
        "p_review": round(p_review, 6),
        "confidence": confidence,
        "band": band,
        "route": route,
        "review_reason": ";".join(dict.fromkeys(flags)),
        "review_reason_text": "; ".join(dict.fromkeys(human_flags)),
        "model": model_label,
        "reasons": " | ".join(dict.fromkeys(reason_parts)),
        "cited_section": cited_section,
        "citation_source": citation_source,
        "guideline_quote": guideline_quote,
        "evidence_url": evidence_url,
        "haiku_reason": str(item.haiku_judge.get("reason") or "") if item.haiku_judge else "",
        "deciding_choice": deciding_choice,
        "top_k_retrieved": "|".join(item.retrieval.top_sections),
        "reranked_sections": "|".join(fused_ranked[: jev.TOP_K]),
        "jev_reranked_sections": "|".join(jev_reranked),
        "rationale_section": str(row.get("rationale_section") or ""),
        "rationale_text": str(row.get("rationale_text") or ""),
    }


def prepare_year_data(
    all_rows: Sequence[dict[str, Any]],
    years: Sequence[int],
    directors: dict[tuple[str, str], dict[str, Any]],
    worded: dict[tuple[str, str], dict[str, Any]],
    state: cm.RunState,
    cand: dict[str, list[str]],
    sections: dict[str, Any],
    rc_cache: dict[str, dict[str, Any]],
) -> dict[int, list[dict[str, Any]]]:
    """Build strictly chronological per-year feature tables across ``years``."""
    data_by_year: dict[int, list[dict[str, Any]]] = {}
    for yr in years:
        yr_rows = cm.year_data(all_rows, yr, directors, worded, state)
        rc.attach_scores(yr_rows, cand, sections, rc_cache)
        for r in yr_rows:
            r["has_cf"] = 1.0 if r["country_fact"] else 0.0
            r["rc_p"] = float(r["rule_p"]) if r["rule_p"] is not None else 0.05
            judged = cm.judge_answer(r, r["director"], state) if r["director"] else None
            r["judge_rule"] = str(judged.get("rule") or "") if judged else ""
        data_by_year[yr] = yr_rows
    return data_by_year


def _build_prepared_items_for_year(
    year_rows: Sequence[dict[str, Any]],
    base_weights: tuple[tuple[float, ...], tuple[float, ...] | None],
    retriever: Any,
    fact_store: PreMeetingFactStore,
    corpus: PolicyCorpus,
    jev_cache: dict[str, dict[str, Any]],
    haiku_cache: dict[str, dict[str, Any]],
    *,
    history_ctx_map: dict[tuple[str, str], dict[str, Any]],
    prior_rat_map: dict[tuple[str, str], dict[str, dict[str, int]]],
    cand: dict[str, list[str]],
    sections: dict[str, Any],
    rc_cache: dict[str, dict[str, Any]],
    top_k: int = jev.TOP_K,
    allow_cache_fallback: bool = False,
) -> tuple[list[PreparedItem], list[dict[str, Any]]]:
    rw, jw = base_weights
    prepared: list[PreparedItem] = []
    missing: list[dict[str, Any]] = []
    for row in year_rows:
        key = (str(row["meeting_id"]), str(row["item_no"]))
        facts = fact_store.facts_for(row)
        retrieval = retriever.retrieve(row, facts=facts, top_k=top_k, include_facts=True)
        findings = jev.build_rule_findings(
            row.get("director"), row.get("worded"), row.get("country_fact")
        )
        body = jev.build_request(
            row,
            retrieval,
            facts,
            corpus,
            history_ctx=history_ctx_map.get(key),
            rule_findings=findings,
        )
        ckey = jev.request_key(body)
        rec = jev_cache.get(ckey)
        xc_tuple = tuple(float(v) for v in row["xc"]) if "xc" in row else None
        has_cf = float(row.get("has_cf", 0.0))
        rc_p = float(row.get("rc_p", 0.05))
        if rec is None:
            if not allow_cache_fallback:
                missing.append(
                    {
                        "meeting_id": row["meeting_id"],
                        "item_no": row["item_no"],
                        "year": str(row["meeting_date"])[:4],
                        "cache_key": ckey,
                    }
                )
                continue
            fallback_p = (
                predict_split_probability(rw, jw, xc_tuple, has_cf, rc_p)
                if xc_tuple is not None
                else 0.05
            )
            scores = {
                "p_against": fallback_p,
                "p_any_rule": 0.0,
                "p_review": 1.0,
                "section_probs": {},
                "deciding_choice": "none",
                "reranked_sections": list(retrieval.top_sections),
            }
        else:
            scores = jev.extract_scores(rec)
        p_base = (
            predict_split_probability(rw, jw, xc_tuple, has_cf, rc_p)
            if xc_tuple is not None
            else float(scores["p_against"])
        )

        haiku_rec = None
        if judge_gate.is_gated(
            p_base, row.get("director"), row.get("worded"), row.get("country_fact")
        ):
            h_body, _ = judge_gate.build_request(
                row,
                retrieval,
                facts,
                corpus,
                history_ctx=history_ctx_map.get(key),
                rule_findings=findings,
            )
            haiku_rec = haiku_cache.get(judge_gate.request_key(h_body))

        reader_alert = str(
            (row.get("director") or {}).get("proxy_alert") or ""
        ) or fact_store.reader_alert_for(row)
        prepared.append(
            PreparedItem(
                row=row,
                retrieval=retrieval,
                facts=facts,
                body=body,
                cache_key=ckey,
                reader_alert=reader_alert,
                scores=scores,
                director=row.get("director"),
                worded=row.get("worded"),
                country_fact=row.get("country_fact"),
                comp=row.get("comp"),
                xc=xc_tuple,
                has_cf=has_cf,
                rc_p=rc_p,
                judge_rule=str(row.get("judge_rule") or ""),
                prior_rat=prior_rat_map.get(key),
                rc_probs=_rule_check_probs(row, cand, sections, rc_cache),
                p_base=p_base,
                haiku_judge=haiku_rec,
            )
        )
    return prepared, missing


def _tune_alpha_jev_cit(
    ranker: CitationRanker,
    val_items: Sequence[PreparedItem],
    corpus: PolicyCorpus,
) -> float:
    """Tune Jev citation rerank blend weight strictly on earlier cached GVG rows."""
    gvg_items = [
        it for it in val_items if str(it.row.get("rationale_section") or "").startswith("GVG ")
    ]
    if not gvg_items:
        return DEFAULT_ALPHA_JEV_CIT
    best = (-1, DEFAULT_ALPHA_JEV_CIT)
    for alpha in (0.0, 0.15, 0.25, 0.35):
        hits = 0
        for it in gvg_items:
            gt = canonicalize_section_id(str(it.row["rationale_section"]))
            feat_map = section_feature_map(
                all_sections=corpus.canonical_sections,
                retrieval=it.retrieval,
                director=it.director,
                worded=it.worded,
                country_fact=it.country_fact,
                judge_rule=it.judge_rule,
                comp_jev_section=str((it.comp or {}).get("jev_cited_section") or ""),
                rc_probs=it.rc_probs or {},
                prior_rat=it.prior_rat or {},
            )
            ranked = ranker.rank(feat_map, it.scores.get("section_probs"), alpha_jev=alpha)
            if ranked and ranked[0] == gt:
                hits += 1
        if hits > best[0] or (hits == best[0] and alpha == DEFAULT_ALPHA_JEV_CIT):
            best = (hits, alpha)
    return best[1]


def evaluate_2025_and_2026(
    all_rows: Sequence[dict[str, Any]],
    retriever: Any,
    fact_store: PreMeetingFactStore,
    corpus: PolicyCorpus,
    jev_cache: dict[str, dict[str, Any]],
    haiku_cache: dict[str, dict[str, Any]] | None = None,
    *,
    top_k: int = jev.TOP_K,
    state: cm.RunState | None = None,
    directors: dict[tuple[str, str], dict[str, Any]] | None = None,
    worded: dict[tuple[str, str], dict[str, Any]] | None = None,
    allow_cache_fallback: bool = False,
) -> dict[str, Any]:
    """Run strictly chronological 2025 validation (<2025) and frozen 2026 holdout (<2026)."""
    haiku_map = {} if haiku_cache is None else haiku_cache
    directors_map = (
        {(r["meeting_id"], r["item_no"]): r for r in br.load_scored()}
        if directors is None
        else directors
    )
    worded_map = (
        {(r["meeting_id"], r["item_no"]): r for r in policy.load_scored() if r["rules"]}
        if worded is None
        else worded
    )
    run_state = cm.RunState() if state is None else state
    sections = rc.load_guidelines()
    cand = rc.candidate_sections(all_rows, sections)
    rc_cache = rc.load_cache()

    history_ctx_map = jev.build_chronological_history_context(all_rows)
    prior_rat_map = build_prior_rationales(all_rows)

    years_needed = list(range(FIRST_YEAR, 2027))
    data_by_year = prepare_year_data(
        all_rows, years_needed, directors_map, worded_map, run_state, cand, sections, rc_cache
    )

    # Strictly chronological base fits for 2024 (<2024), 2025 (<2025), and 2026 (<2026).
    base_24 = fit_split_logistic(data_by_year, list(range(FIRST_YEAR, 2024)))
    base_25 = fit_split_logistic(data_by_year, list(range(FIRST_YEAR, 2025)))
    base_26 = fit_split_logistic(data_by_year, list(range(FIRST_YEAR, 2026)))

    items_2024, miss_2024 = _build_prepared_items_for_year(
        data_by_year[2024],
        base_24,
        retriever,
        fact_store,
        corpus,
        jev_cache,
        haiku_map,
        history_ctx_map=history_ctx_map,
        prior_rat_map=prior_rat_map,
        cand=cand,
        sections=sections,
        rc_cache=rc_cache,
        top_k=top_k,
        allow_cache_fallback=allow_cache_fallback,
    )
    items_2025, miss_2025 = _build_prepared_items_for_year(
        data_by_year[2025],
        base_25,
        retriever,
        fact_store,
        corpus,
        jev_cache,
        haiku_map,
        history_ctx_map=history_ctx_map,
        prior_rat_map=prior_rat_map,
        cand=cand,
        sections=sections,
        rc_cache=rc_cache,
        top_k=top_k,
        allow_cache_fallback=allow_cache_fallback,
    )
    items_2026, miss_2026 = _build_prepared_items_for_year(
        data_by_year[2026],
        base_26,
        retriever,
        fact_store,
        corpus,
        jev_cache,
        haiku_map,
        history_ctx_map=history_ctx_map,
        prior_rat_map=prior_rat_map,
        cand=cand,
        sections=sections,
        rc_cache=rc_cache,
        top_k=top_k,
        allow_cache_fallback=allow_cache_fallback,
    )
    if miss_2025 or miss_2026:
        raise RuntimeError(
            f"Incomplete Jev cache coverage: missing_2025={len(miss_2025)}, "
            f"missing_2026={len(miss_2026)}. Refusing to write partial evaluation outputs."
        )

    # Precompute citation training features for GVG rows across 2021..2025.
    gvg_examples_by_year: dict[int, list[tuple[str, dict[str, list[float]]]]] = {}
    for yr in range(FIRST_YEAR, 2026):
        examples: list[tuple[str, dict[str, list[float]]]] = []
        for r in data_by_year[yr]:
            raw_sec = str(r.get("rationale_section") or "")
            if not raw_sec.startswith("GVG "):
                continue
            key = (str(r["meeting_id"]), str(r["item_no"]))
            facts = fact_store.facts_for(r)
            retrieval = retriever.retrieve(r, facts=facts, top_k=top_k, include_facts=True)
            fmap = section_feature_map(
                all_sections=corpus.canonical_sections,
                retrieval=retrieval,
                director=r.get("director"),
                worded=r.get("worded"),
                country_fact=r.get("country_fact"),
                judge_rule=str(r.get("judge_rule") or ""),
                comp_jev_section=str((r.get("comp") or {}).get("jev_cited_section") or ""),
                rc_probs=_rule_check_probs(r, cand, sections, rc_cache),
                prior_rat=prior_rat_map.get(key, {}),
            )
            examples.append((canonicalize_section_id(raw_sec), fmap))
        gvg_examples_by_year[yr] = examples

    # --- 2025 Validation (strictly trained on 2021..2024; stacker & thr on 2024 OOF) ---
    train_years_25 = list(range(FIRST_YEAR, 2025))
    stack_w_25, t_ag_25 = fit_stacker_and_threshold_oof(items_2024)
    low_mot_25 = tune_low_thr_mot_oof(data_by_year, train_years_25)
    cit_ranker_24 = CitationRanker.fit(
        [ex for y in range(FIRST_YEAR, 2024) for ex in gvg_examples_by_year[y]],
        corpus.canonical_sections,
    )
    alpha_25 = (
        _tune_alpha_jev_cit(cit_ranker_24, items_2024, corpus)
        if not miss_2024
        else DEFAULT_ALPHA_JEV_CIT
    )
    cit_ranker_25 = CitationRanker.fit(
        [ex for y in train_years_25 for ex in gvg_examples_by_year[y]],
        corpus.canonical_sections,
    )
    params_2025 = HybridParams(
        rest_weights=base_25[0],
        judged_weights=base_25[1],
        stack_weights=stack_w_25,
        t_against=t_ag_25,
        low_thr_for=LOW_THR_FOR,
        low_thr_mot=low_mot_25,
        alpha_jev_cit=alpha_25,
    )
    before_2025 = [r for r in all_rows if int(r["meeting_date"][:4]) < 2025]
    known_2025 = {str(r["company_id"]) for r in before_2025}
    vocab_2025 = rb.ballot_vocabulary(r["proposal_text"] for r in before_2025)
    abstain_2025 = policy.abstain_markets(before_2025)
    preds_2025 = [
        score_item(
            it,
            params_2025,
            known_companies=known_2025,
            vocabulary=vocab_2025,
            abstain=abstain_2025,
            corpus=corpus,
            citation_ranker=cit_ranker_25,
        )
        for it in items_2025
    ]

    # --- 2026 Holdout (strictly trained & frozen on 2021..2025; stacker & thr on 2024+2025 OOF) ---
    train_years_26 = list(range(FIRST_YEAR, 2026))
    stack_w_26, t_ag_26 = fit_stacker_and_threshold_oof([*items_2024, *items_2025])
    low_mot_26 = tune_low_thr_mot_oof(data_by_year, train_years_26)
    alpha_26 = _tune_alpha_jev_cit(cit_ranker_25, items_2025, corpus)
    cit_ranker_26 = CitationRanker.fit(
        [ex for y in train_years_26 for ex in gvg_examples_by_year[y]],
        corpus.canonical_sections,
    )
    params_2026 = HybridParams(
        rest_weights=base_26[0],
        judged_weights=base_26[1],
        stack_weights=stack_w_26,
        t_against=t_ag_26,
        low_thr_for=LOW_THR_FOR,
        low_thr_mot=low_mot_26,
        alpha_jev_cit=alpha_26,
    )
    before_2026 = [r for r in all_rows if int(r["meeting_date"][:4]) < 2026]
    known_2026 = {str(r["company_id"]) for r in before_2026}
    vocab_2026 = rb.ballot_vocabulary(r["proposal_text"] for r in before_2026)
    abstain_2026 = policy.abstain_markets(before_2026)
    preds_2026 = [
        score_item(
            it,
            params_2026,
            known_companies=known_2026,
            vocabulary=vocab_2026,
            abstain=abstain_2026,
            corpus=corpus,
            citation_ranker=cit_ranker_26,
        )
        for it in items_2026
    ]

    return {
        "predictions_2025": preds_2025,
        "predictions_2026": preds_2026,
        "params_2025": params_2025,
        "params_2026": params_2026,
    }


def predict_2026(
    rows: Sequence[dict[str, Any]] | None = None,
    *,
    state: cm.RunState | None = None,
    directors: dict[tuple[str, str], dict[str, Any]] | None = None,
    allow_cache_fallback: bool = False,
) -> list[dict[str, Any]]:
    """Replay the frozen <2026 hybrid RAG + Jev v2 + gated Haiku 5.5 pipeline offline."""
    all_rows = list(bm.read_votes(paths.VOTES) if rows is None else rows)
    if rows is not None:
        rb.restore_known_items(
            [r for r in all_rows if int(str(r["meeting_date"])[:4]) == 2026],
            [r for r in all_rows if int(str(r["meeting_date"])[:4]) < 2026],
        )
    corpus = load_corpus(include_papers=True)
    retriever = PolicyRetriever(corpus=corpus, include_papers=True)
    fact_store = PreMeetingFactStore()
    jev_cache = jev.load_cache()
    haiku_cache = judge_gate.load_cache()
    out = evaluate_2025_and_2026(
        all_rows,
        retriever,
        fact_store,
        corpus,
        jev_cache,
        haiku_cache,
        state=state,
        directors=directors,
        allow_cache_fallback=allow_cache_fallback,
    )
    return out["predictions_2026"]
