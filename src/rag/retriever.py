"""Pure-text scikit-learn TF-IDF retriever and zero-leakage pre-meeting fact loader."""

from __future__ import annotations

import argparse
import copy
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src import data as paths
from src.evidence import fetch_board_facts as fb
from src.models import history as bm
from src.rag.corpus import (
    PolicyCorpus,
    PositionPaper,
    Subsection,
    canonicalize_section_id,
    load_corpus,
)
from src.rules import board as br
from src.rules import directors as dr
from src.rules import policy as pw

COMPANY_SUFFIXES = (
    "Corporation",
    "Holdings",
    "Limited",
    "Company",
    "Group",
    "Corp.",
    "Corp",
    "Inc.",
    "Inc",
    "Ltd.",
    "Ltd",
    "Co.",
    "Co",
    "PLC",
    "LLC",
    "LP",
    "ASA",
    "GmbH",
    "KGaA",
    "AS",
    "AB",
    "AG",
    "SA",
    "NV",
    "SE",
    "KK",
)

PROPOSAL_TYPE_PHRASES = {
    "ANTITAKEOVER": "anti-takeover takeover defense poison pill",
    "ARTICLES": "governing documents articles charter bylaws",
    "AUDITOR": "external auditor appointment audit fees",
    "CLASSIFY_BOARD": "classified staggered board election term",
    "DIRECTOR_ELECTION": "director election",
    "DIRECTOR_PAY": "director remuneration compensation",
    "DISCHARGE": "discharge board liability",
    "DIVIDEND": "dividend financial statements",
    "DUAL_CLASS": "voting rights multiple share classes",
    "EQUITY_PLAN": "remuneration equity plan incentive",
    "FIN_STATEMENTS": "financial statements annual report",
    "MERGER": "merger acquisition corporate transaction",
    "OTHER_BUSINESS": "other business insufficient information",
    "OTHER_MGMT": "",
    "ROUTINE": "shareholder meeting procedural",
    "RPT": "related party transaction",
    "SAY_ON_PAY": "say on pay remuneration",
    "SAY_ON_PAY_FREQ": "say on pay remuneration",
    "SHARE_ISSUANCE": "share issuance pre-emptive rights dilution",
    "SHARE_REPURCHASE": "share repurchase capital",
    "SHP_GOVERNANCE": "shareholder proposal governance",
    "SHP_INDEP_CHAIR": "shareholder proposal independent chairperson ceo",
    "SHP_OTHER": "shareholder proposal",
    "SHP_SUSTAINABILITY": "shareholder proposal sustainability environmental climate social",
}

_SUFFIX_RE = re.compile(
    r"(?:,?\s+\b(?:" + "|".join(re.escape(s.rstrip(".")) for s in COMPANY_SUFFIXES) + r")\.?)+$",
    re.I,
)
_LEADING_THE_RE = re.compile(r"^the\s+", re.I)
_ELECT_DIRECTOR_RE = re.compile(
    r"^((?:re-?)?elect\s+(?:alternate\s+)?director"
    r"(?:\s+and\s+(?:audit|remuneration|compensation|nomination)\s+committee\s+(?:member|chair))?"
    r"\s+)(.+)$",
    re.I,
)
_ELECT_AS_DIRECTOR_RE = re.compile(r"^((?:re-?)?elect\s+)(.+?)(\s+as\s+.+)$", re.I)


def extract_nominee_name(proposal_text: str) -> str | None:
    """Extract nominee name from Elect/Re-elect director ballot text."""
    clean = proposal_text.strip()
    direct = dr.nominee_name(clean)
    if direct:
        return direct.strip()
    m = _ELECT_DIRECTOR_RE.match(clean)
    if m:
        return m.group(2).strip()
    m = _ELECT_AS_DIRECTOR_RE.match(clean)
    if m:
        return m.group(2).strip()
    return None


def strip_company_suffixes(company: str) -> str:
    """Strip leading 'The' and trailing legal entity suffixes from a company name."""
    name = re.sub(r"\s+", " ", company or "").strip(" ,.")
    if not name:
        return ""
    prev = None
    while prev != name:
        prev = name
        name = _SUFFIX_RE.sub("", name).strip(" ,.")
    name = _LEADING_THE_RE.sub("", name).strip(" ,.")
    return name


def anonymize_proposal_text(
    proposal_text: str,
    company: str = "",
    proposal_type: str = "",
) -> str:
    """Mask nominee and issuer names in proposal wording without corrupting common words."""
    text = proposal_text or ""
    if proposal_type == "DIRECTOR_ELECTION" or _ELECT_DIRECTOR_RE.match(text.strip()):
        m = _ELECT_DIRECTOR_RE.match(text.strip())
        if m:
            text = f"{m.group(1)}NOMINEE"
        else:
            m2 = _ELECT_AS_DIRECTOR_RE.match(text.strip())
            if m2:
                text = f"{m2.group(1)}NOMINEE{m2.group(3)}"

    raw_company = re.sub(r"\s+", " ", company or "").strip()
    core_company = strip_company_suffixes(raw_company)
    candidates: list[str] = []
    for cand in (raw_company, core_company):
        if cand and len(cand) >= 2 and cand not in candidates:
            candidates.append(cand)
    candidates.sort(key=len, reverse=True)

    for cand in candidates:
        is_single_word = len(cand.split()) == 1
        flags = 0 if is_single_word else re.I
        pattern = re.compile(r"\b" + re.escape(cand) + r"\b", flags)
        text = pattern.sub("ISSUER", text)
    return text


def _safe_ratio(part: float | None, whole: float | None) -> float | None:
    if part is None or whole is None or whole <= 0:
        return None
    return round(float(part) / float(whole), 4)


def _verified_answer(
    fact: dict[str, Any] | None,
    *,
    require_verified_values: tuple[str, ...] = (),
) -> Any:
    if not isinstance(fact, dict):
        return None
    ans = fact.get("answer")
    if ans in (None, "unknown"):
        return None
    if require_verified_values and ans in require_verified_values and not fact.get("verified"):
        return None
    return ans


def sanitize_board_record(
    rec: dict[str, Any],
    row: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    """Extract zero-leakage numeric/boolean facts and reader_alert from one board_facts record."""
    answers = rec.get("answers") or {}
    board = copy.deepcopy(answers.get("board") or {})
    nominees = copy.deepcopy(answers.get("nominees") or [])
    br.count_women(board, nominees)

    company_name = str(rec.get("company") or "")
    for nominee in nominees:
        br.mark_founder(nominee, company_name)

    board_size = _verified_answer(board.get("board_size"))
    indep_count = _verified_answer(board.get("independent_directors"))
    women_count = _verified_answer(board.get("women_directors"))
    audit_members = _verified_answer(board.get("audit_committee_members"))
    audit_indep = _verified_answer(board.get("audit_committee_independent"))
    prior_pay = _verified_answer(board.get("prior_pay_support_pct"))
    largest_holder = _verified_answer(board.get("largest_holder_voting_pct"))

    facts: dict[str, Any] = {
        "board_size": board_size,
        "independent_directors": indep_count,
        "board_independence_ratio": _safe_ratio(indep_count, board_size),
        "women_directors": women_count,
        "controlled_company": _verified_answer(
            board.get("controlled_company"), require_verified_values=("yes",)
        ),
        "classified_board": _verified_answer(
            board.get("classified_board"), require_verified_values=("yes",)
        ),
        "audit_committee_members": audit_members,
        "audit_committee_independent": audit_indep,
        "audit_independence_ratio": _safe_ratio(audit_indep, audit_members),
        "prior_pay_support_pct": prior_pay,
        "majority_proposal_not_acted_on": _verified_answer(
            board.get("majority_proposal_not_acted_on"), require_verified_values=("yes",)
        ),
        "bylaws_changed_without_vote": _verified_answer(
            board.get("bylaws_changed_without_vote"), require_verified_values=("yes",)
        ),
        "largest_holder_voting_pct": largest_holder,
        "has_reader_alert": bool(rec.get("reader_alert")),
        "verified_board": {
            k: bool((board.get(k) or {}).get("verified"))
            for k in (
                "board_size",
                "independent_directors",
                "women_directors",
                "controlled_company",
                "classified_board",
                "audit_committee_members",
                "audit_committee_independent",
                "prior_pay_support_pct",
                "majority_proposal_not_acted_on",
                "bylaws_changed_without_vote",
            )
        },
    }

    if row.get("proposal_type") == "DIRECTOR_ELECTION":
        ballot_nominee = dr.nominee_name(row.get("proposal_text", ""))
        if ballot_nominee:
            target = ballot_nominee.strip()
            matched = next(
                (n for n in nominees if n.get("ballot_name") == target and n.get("found")),
                None,
            )
            if matched is not None:
                others = br.val(matched, "other_public_boards")
                exec_val = br.is_executive(matched)
                founder_val = br.is_founder(matched)
                ceo_val = _verified_answer(matched.get("ceo"))
                chair_val = _verified_answer(matched.get("board_chair"))
                attended_low = _verified_answer(
                    matched.get("attended_under_75_pct"), require_verified_values=("yes",)
                )
                facts.update(
                    {
                        "nominee_found": True,
                        "independent": _verified_answer(matched.get("independent")),
                        "executive": exec_val if exec_val not in (None, "unknown") else None,
                        "ceo": ceo_val,
                        "board_chair": chair_val,
                        "chair_and_ceo": ceo_val == "yes" and chair_val == "yes",
                        "founder_here": bool(founder_val),
                        "audit_committee": _verified_answer(matched.get("audit_committee")),
                        "pay_committee": _verified_answer(matched.get("pay_committee")),
                        "nomination_committee": _verified_answer(
                            matched.get("nomination_committee")
                        ),
                        "other_public_boards_count": len(others)
                        if isinstance(others, list)
                        else None,
                        "chairs_other_board": _verified_answer(matched.get("chairs_other_board")),
                        "executive_elsewhere": _verified_answer(matched.get("executive_elsewhere")),
                        "attended_under_75_pct": attended_low,
                        "director_since": _verified_answer(matched.get("director_since")),
                        "verified_nominee": {
                            k: bool((matched.get(k) or {}).get("verified"))
                            for k in (
                                "independent",
                                "executive",
                                "ceo",
                                "board_chair",
                                "other_public_boards",
                                "attended_under_75_pct",
                                "founder",
                            )
                        },
                    }
                )

    cleaned = {k: v for k, v in facts.items() if v is not None}
    return cleaned, str(rec.get("reader_alert") or "")


class PreMeetingFactStore:
    """Zero-leakage loader of pre-meeting board, SEC Form 3/4/5, and Japan EDINET facts."""

    def __init__(
        self,
        board_cache: dict[tuple[str, str], dict[str, Any]] | None = None,
        roles: tuple[dict[str, dict[str, str]], dict[str, list[tuple[str, ...]]]] | None = None,
        company_facts: dict[tuple[str, str], dict[str, str]] | None = None,
    ) -> None:
        self.board_cache = fb.load_cache() if board_cache is None else board_cache
        self.people_at, self.reports = dr.load_roles() if roles is None else roles
        self.company_facts = pw.load_facts() if company_facts is None else company_facts

    def reader_alert_for(self, row: dict[str, Any]) -> str:
        """Return proxy reader_alert snippet for security guardrail checks (never sent to Jev)."""
        rec = self.board_cache.get((row.get("company_id", ""), row.get("meeting_date", "")))
        return str(rec.get("reader_alert") or "") if rec else ""

    def facts_for(self, row: dict[str, Any]) -> dict[str, Any] | None:
        """Return sanitized pre-meeting facts for ``row``, or None if no source applies."""
        out: dict[str, Any] = {}

        rec = self.board_cache.get((row.get("company_id", ""), row.get("meeting_date", "")))
        if rec is not None:
            board_facts, _ = sanitize_board_record(rec, row)
            out.update(board_facts)

        if row.get("proposal_type") == "DIRECTOR_ELECTION":
            sec = dr.facts_for(row, self.people_at, self.reports)
            if sec and sec.get("matched") and sec.get("has_reports"):
                out["sec_executive"] = bool(sec["executive"])
                out["sec_chair_ceo"] = bool(sec["chair_ceo"])
                out["sec_boards"] = int(sec["boards"])

        jp_raw = self.company_facts.get((row.get("meeting_id", ""), row.get("item_no", "")))
        if jp_raw and jp_raw.get("jp_found") == "1":
            role = pw.japan_role(jp_raw)
            share = pw.number(jp_raw, "jp_independent_share")
            if role is not None:
                out["japan_role"] = role
            if share is not None:
                out["jp_independent_share"] = round(float(share), 4)

        return out or None


def summarize_facts_for_query(facts: dict[str, Any] | None, row: dict[str, Any]) -> list[str]:
    """Convert sanitized pre-meeting facts into plain factual phrases (zero leakage)."""
    if not facts:
        return []
    phrases: list[str] = []

    board_ratio = facts.get("board_independence_ratio")
    controlled = facts.get("controlled_company") == "yes"
    indep = facts.get("independent")
    execu = facts.get("executive")
    need = 1 / 3 if controlled else 0.5
    if controlled:
        phrases.append("majority-controlled company")
    if indep == "no":
        phrases.append("non-independent director")
    if execu == "yes":
        phrases.append("executive director")
    if board_ratio is not None and board_ratio < need:
        phrases.append(
            "board less than one third independent"
            if controlled
            else "board less than 50 percent independent"
        )

    on = ("chair", "member")
    if facts.get("pay_committee") in on:
        phrases.append("remuneration compensation committee member")
    if facts.get("audit_committee") in on:
        phrases.append("audit committee member")
    if facts.get("nomination_committee") in on:
        phrases.append("nomination governance committee member")
    audit_ratio = facts.get("audit_independence_ratio")
    if audit_ratio is not None and audit_ratio < 0.5:
        phrases.append("audit committee less than 50 percent independent")

    if facts.get("chair_and_ceo") or facts.get("sec_chair_ceo"):
        phrases.append(
            "founder chairperson and ceo"
            if facts.get("founder_here")
            else "chairperson and ceo combined"
        )
    else:
        if facts.get("ceo") == "yes":
            phrases.append("chief executive officer ceo")
        if facts.get("board_chair") == "yes":
            phrases.append("board chairperson")
        if facts.get("board_chair") == "yes" and facts.get("chairs_other_board") == "yes":
            phrases.append("chairs another company board")
    if facts.get("sec_executive"):
        phrases.append("executive officer")

    boards_proxy = facts.get("other_public_boards_count")
    sec_boards = facts.get("sec_boards")
    if (boards_proxy is not None and boards_proxy + 1 > 5) or (
        sec_boards is not None and sec_boards > 5
    ):
        phrases.append("sits on more than five boards time commitment")
    if facts.get("attended_under_75_pct") == "yes":
        phrases.append("attended fewer than 75 percent of board meetings")

    women = facts.get("women_directors")
    size = facts.get("board_size")
    if women is not None and size and min(women, size - women) < 2:
        phrases.append("board diversity fewer than two women directors")

    if facts.get("classified_board") == "yes":
        phrases.append("classified staggered board election term")
    prior_pay = facts.get("prior_pay_support_pct")
    if prior_pay is not None and prior_pay < 70:
        phrases.append("low shareholder support for prior remuneration pay proposal")
    if facts.get("majority_proposal_not_acted_on") == "yes":
        phrases.append("failed to act on majority-supported shareholder proposal")
    if facts.get("bylaws_changed_without_vote") == "yes":
        phrases.append("amended governing documents without shareholder approval")

    jp_role = facts.get("japan_role")
    jp_share = facts.get("jp_independent_share")
    if jp_role == "top executive":
        phrases.append("top executive representative director")
    if jp_share is not None and jp_share < 0.5:
        phrases.append("board less than 50 percent independent")

    return list(dict.fromkeys(phrases))


def build_query(
    row: dict[str, Any],
    facts: dict[str, Any] | None = None,
    *,
    include_facts: bool = True,
) -> str:
    """Build a non-leaky retrieval query from legitimate pre-meeting proposal fields."""
    ptype = str(row.get("proposal_type") or "")
    anon_text = anonymize_proposal_text(
        str(row.get("proposal_text") or ""),
        company=str(row.get("company") or ""),
        proposal_type=ptype,
    )
    market_code = str(row.get("market") or "")
    market_text = (
        "developed markets"
        if market_code == "DM"
        else "emerging markets"
        if market_code == "EM"
        else market_code
    )
    parts = [
        anon_text,
        PROPOSAL_TYPE_PHRASES.get(ptype, ptype.replace("_", " ").lower()),
        f"{str(row.get('proponent') or '').lower()} proposal",
        market_text,
        str(row.get("country") or ""),
    ]
    if include_facts and facts:
        parts.extend(summarize_facts_for_query(facts, row))
    return " ".join(p for p in parts if p).strip()


@dataclass(frozen=True)
class CandidateBundle:
    canonical_section_id: str
    score: float
    subsections: tuple[Subsection, ...]
    matched_papers: tuple[PositionPaper, ...]


@dataclass(frozen=True)
class RetrievalResult:
    query: str
    ranked_sections: tuple[tuple[str, float], ...]
    top_sections: tuple[str, ...]
    candidates: tuple[CandidateBundle, ...]
    matched_papers: tuple[PositionPaper, ...]


class PolicyRetriever:
    """Pure-text scikit-learn TF-IDF retriever over NBIM's policy guidelines (no avledet)."""

    def __init__(
        self,
        corpus: PolicyCorpus | None = None,
        *,
        include_papers: bool = False,
        word_weight: float = 0.5,
        char_weight: float = 0.5,
        sub_weight: float = 0.8,
        rule_weight: float = 0.2,
    ) -> None:
        self.corpus = load_corpus(include_papers=include_papers) if corpus is None else corpus
        self.include_papers = include_papers and bool(self.corpus.papers)
        self.word_weight = word_weight
        self.char_weight = char_weight
        self.sub_weight = sub_weight
        self.rule_weight = rule_weight

        self._paper_by_section: dict[str, tuple[PositionPaper, ...]] = {}
        if self.include_papers:
            self._match_papers_by_text()

        # Build 19 subsection documents + 76 rule documents purely from policy text.
        self._doc_texts: list[str] = []
        self._sub_indices: dict[str, int] = {}
        self._rule_indices: dict[str, list[int]] = {}

        for sub in self.corpus.subsections:
            sec_rules = self.corpus.rules_by_section.get(sub.section_id, ())
            doc = " ".join(
                [
                    sub.pillar,
                    sub.section,
                    sub.title,
                    sub.intro_text,
                    " ".join(r.text for r in sec_rules),
                ]
            )
            if self.include_papers:
                for paper in self._paper_by_section.get(sub.section_id, ()):
                    doc += f" {paper.title} {paper.position}"
            self._sub_indices[sub.section_id] = len(self._doc_texts)
            self._doc_texts.append(doc)
            self._rule_indices[sub.section_id] = []

        for rule in self.corpus.rules:
            sub = self.corpus.subsections_by_id[rule.section_id]
            doc = f"{sub.pillar} {sub.section} {sub.title} {sub.intro_text} {rule.text}"
            self._rule_indices[rule.section_id].append(len(self._doc_texts))
            self._doc_texts.append(doc)

        self._word_vec = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            stop_words="english",
        )
        self._char_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
        )
        self._doc_word = self._word_vec.fit_transform(self._doc_texts)
        self._doc_char = self._char_vec.fit_transform(self._doc_texts)

        if self.include_papers:
            paper_docs = [f"{p.title} {p.position} {p.text}" for p in self.corpus.papers]
            self._paper_word_vec = TfidfVectorizer(
                ngram_range=(1, 2),
                sublinear_tf=True,
                stop_words="english",
            )
            self._paper_word_mat = self._paper_word_vec.fit_transform(paper_docs)
        else:
            self._paper_word_vec = None
            self._paper_word_mat = None

    def _match_papers_by_text(self) -> None:
        """Select top matching position paper per subsection purely by TF-IDF text cosine."""
        sub_docs = [
            f"{u.pillar} {u.section} {u.title} {u.intro_text} "
            + " ".join(r.text for r in self.corpus.rules_by_section.get(u.section_id, ()))
            for u in self.corpus.subsections
        ]
        paper_docs = [f"{p.title} {p.position}" for p in self.corpus.papers]
        vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        vec.fit(sub_docs + paper_docs)
        sub_mat = vec.transform(sub_docs)
        paper_mat = vec.transform(paper_docs)
        sims = cosine_similarity(sub_mat, paper_mat)
        for idx, sub in enumerate(self.corpus.subsections):
            best_idx = int(np.argmax(sims[idx]))
            if sims[idx, best_idx] >= 0.08:
                self._paper_by_section[sub.section_id] = (self.corpus.papers[best_idx],)
            else:
                self._paper_by_section[sub.section_id] = ()

    def retrieve(
        self,
        row: dict[str, Any],
        facts: dict[str, Any] | None = None,
        *,
        top_k: int = 5,
        include_facts: bool = True,
    ) -> RetrievalResult:
        """Rank all 18 canonical guideline sections for ``row`` using pure text similarity."""
        query = build_query(row, facts, include_facts=include_facts)
        q_word = self._word_vec.transform([query])
        q_char = self._char_vec.transform([query])

        sim_word = cosine_similarity(q_word, self._doc_word)[0]
        sim_char = cosine_similarity(q_char, self._doc_char)[0]
        scores = self.word_weight * sim_word + self.char_weight * sim_char

        sub_scores: dict[str, float] = {}
        for sub in self.corpus.subsections:
            s_idx = self._sub_indices[sub.section_id]
            s_score = float(scores[s_idx])
            r_idxs = self._rule_indices[sub.section_id]
            if r_idxs:
                r_vals = sorted((float(scores[i]) for i in r_idxs), reverse=True)
                top2_mean = float(np.mean(r_vals[:2]))
                r_score = 0.5 * r_vals[0] + 0.5 * top2_mean
            else:
                r_score = s_score
            sub_scores[sub.section_id] = self.sub_weight * s_score + self.rule_weight * r_score

        canon_scores: dict[str, float] = {}
        for canon_id, subs in self.corpus.canonical_groups.items():
            canon_scores[canon_id] = max(sub_scores[u.section_id] for u in subs)

        ranked = tuple(
            sorted(canon_scores.items(), key=lambda kv: (-kv[1], kv[0])),
        )
        top_sections = tuple(cid for cid, _ in ranked[:top_k])

        matched_papers: tuple[PositionPaper, ...] = ()
        if self.include_papers and self._paper_word_vec is not None:
            pq = self._paper_word_vec.transform([query])
            psims = cosine_similarity(pq, self._paper_word_mat)[0]
            top_p = sorted(range(len(psims)), key=lambda i: -float(psims[i]))[:2]
            matched_papers = tuple(self.corpus.papers[i] for i in top_p if float(psims[i]) > 0.02)

        bundles: list[CandidateBundle] = []
        for cid, score in ranked[:top_k]:
            subs = self.corpus.canonical_groups[cid]
            seen_papers: list[PositionPaper] = []
            if self.include_papers:
                for sub in subs:
                    for p in self._paper_by_section.get(sub.section_id, ()):
                        if p not in seen_papers:
                            seen_papers.append(p)
            bundles.append(
                CandidateBundle(
                    canonical_section_id=cid,
                    score=round(score, 6),
                    subsections=subs,
                    matched_papers=tuple(seen_papers),
                )
            )

        return RetrievalResult(
            query=query,
            ranked_sections=ranked,
            top_sections=top_sections,
            candidates=tuple(bundles),
            matched_papers=matched_papers,
        )


def ground_truth_gvg_rows(year: int, votes_path: str = paths.VOTES) -> list[dict[str, Any]]:
    """Return rows for ``year`` where ``rationale_section`` starts with ``'GVG '``."""
    prefix = f"{year}-"
    return [
        r
        for r in bm.read_votes(votes_path)
        if r["meeting_date"].startswith(prefix) and r["rationale_section"].startswith("GVG ")
    ]


def evaluate_stage1(
    year: int,
    retriever: PolicyRetriever,
    fact_store: PreMeetingFactStore | None = None,
    *,
    include_facts: bool = True,
    ks: Sequence[int] = (1, 3, 5, 8),
    votes_path: str = paths.VOTES,
) -> dict[str, Any]:
    """Compute Stage 1 Recall@K and MRR over GVG ground-truth rows for ``year``."""
    rows = ground_truth_gvg_rows(year, votes_path=votes_path)
    if not rows:
        raise ValueError(f"No GVG ground-truth rows found for year {year}")

    hits = {k: 0 for k in ks}
    rr_sum = 0.0
    ranks: list[int] = []

    for row in rows:
        gt = canonicalize_section_id(row["rationale_section"])
        facts = fact_store.facts_for(row) if (include_facts and fact_store is not None) else None
        res = retriever.retrieve(row, facts=facts, top_k=max(ks), include_facts=include_facts)
        ranked_ids = [cid for cid, _ in res.ranked_sections]
        rank = ranked_ids.index(gt) + 1 if gt in ranked_ids else len(ranked_ids) + 1
        ranks.append(rank)
        rr_sum += 1.0 / rank if gt in ranked_ids else 0.0
        for k in ks:
            if rank <= k:
                hits[k] += 1

    n = len(rows)
    return {
        "year": year,
        "n": n,
        "recall_at_k": {k: hits[k] / n for k in ks},
        "hits_at_k": hits,
        "mrr": rr_sum / n,
        "mean_rank": float(np.mean(ranks)),
    }


def run_stage1_ablation(
    years: Sequence[int] = (2025, 2026),
    fact_store: PreMeetingFactStore | None = None,
    votes_path: str = paths.VOTES,
) -> list[dict[str, Any]]:
    """Evaluate all 4 Stage 1 ablations (corpus x pre-meeting facts) across ``years``."""
    store = PreMeetingFactStore() if fact_store is None else fact_store
    retrievers = {
        False: PolicyRetriever(include_papers=False),
        True: PolicyRetriever(include_papers=True),
    }
    configs = [
        ("guidelines_only + proposal_only", False, False),
        ("guidelines_only + with_premeeting_facts", False, True),
        ("guidelines_plus_papers + proposal_only", True, False),
        ("guidelines_plus_papers + with_premeeting_facts", True, True),
    ]
    results: list[dict[str, Any]] = []
    for year in years:
        for label, inc_papers, inc_facts in configs:
            metrics = evaluate_stage1(
                year,
                retrievers[inc_papers],
                store,
                include_facts=inc_facts,
                votes_path=votes_path,
            )
            metrics["config"] = label
            metrics["include_papers"] = inc_papers
            metrics["include_facts"] = inc_facts
            results.append(metrics)
    return results


def _format_ablation_report(results: list[dict[str, Any]]) -> str:
    lines = [
        "Stage 1 Offline Retrieval Ablation (pure text TF-IDF, zero avledet)",
        "-" * 92,
        f"{'Year':<6} {'Config':<46} {'R@1':>7} {'R@3':>7} {'R@5':>7} {'R@8':>7} {'MRR':>7}",
        "-" * 92,
    ]
    for r in results:
        rec = r["recall_at_k"]
        lines.append(
            f"{r['year']:<6} {r['config']:<46} "
            f"{rec[1]:>6.1%} {rec[3]:>6.1%} {rec[5]:>6.1%} {rec[8]:>6.1%} {r['mrr']:>7.3f}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 1 pure-RAG Recall@K ablation.")
    parser.add_argument("--years", type=int, nargs="+", default=[2025, 2026])
    args = parser.parse_args()
    results = run_stage1_ablation(years=args.years)
    print(_format_ablation_report(results))


if __name__ == "__main__":
    main()
