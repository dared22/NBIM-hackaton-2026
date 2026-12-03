"""Pure NBIM voting policy corpus loader (strictly excluding ``avledet``)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, is_dataclass
from typing import Any

from src import data as paths

FORBIDDEN_KEY = "avledet"
FORBIDDEN_SUBKEYS = ("handling", "forslagstype", "marked", "skjonn")


@dataclass(frozen=True)
class Principle:
    id: str
    title: str
    page: int
    text: str


@dataclass(frozen=True)
class Subsection:
    section_id: str
    canonical_section_id: str
    pillar: str
    section: str
    title: str
    page: int
    intro: tuple[str, ...]

    @property
    def intro_text(self) -> str:
        return " ".join(self.intro)


@dataclass(frozen=True)
class Rule:
    id: str
    section_id: str
    canonical_section_id: str
    page: int
    text: str


@dataclass(frozen=True)
class PositionPaper:
    slug: str
    title: str
    url: str
    position: str
    text: str


def canonicalize_section_id(section_id: str) -> str:
    """Normalize section IDs for ground-truth matching (``6.2-AT`` -> ``6.2``)."""
    clean = section_id.removeprefix("GVG ").strip()
    return "6.2" if clean == "6.2-AT" else clean


def contains_avledet(obj: Any) -> bool:
    """Return True if ``avledet`` (or any of its key names) appears in ``obj``."""
    if is_dataclass(obj) and not isinstance(obj, type):
        obj = asdict(obj)
    if isinstance(obj, dict):
        for k, v in obj.items():
            key_str = str(k).lower()
            if FORBIDDEN_KEY in key_str or key_str in FORBIDDEN_SUBKEYS:
                return True
            if contains_avledet(v):
                return True
        return False
    if isinstance(obj, (list, tuple, set, frozenset)):
        return any(contains_avledet(item) for item in obj)
    if isinstance(obj, str):
        return FORBIDDEN_KEY in obj.lower()
    return False


def assert_no_avledet(obj: Any) -> None:
    """Raise ValueError if ``avledet`` metadata entered a corpus object."""
    if contains_avledet(obj):
        raise ValueError("Forbidden 'avledet' metadata detected in pure RAG corpus object")


@dataclass(frozen=True)
class PolicyCorpus:
    principles: tuple[Principle, ...]
    subsections: tuple[Subsection, ...]
    rules: tuple[Rule, ...]
    papers: tuple[PositionPaper, ...]
    subsections_by_id: dict[str, Subsection]
    rules_by_id: dict[str, Rule]
    rules_by_section: dict[str, tuple[Rule, ...]]
    canonical_sections: tuple[str, ...]
    canonical_groups: dict[str, tuple[Subsection, ...]]

    def __post_init__(self) -> None:
        assert_no_avledet(self.principles)
        assert_no_avledet(self.subsections)
        assert_no_avledet(self.rules)
        assert_no_avledet(self.papers)

    def rules_for_canonical(self, canonical_id: str) -> tuple[Rule, ...]:
        """All rules across subsections belonging to ``canonical_id`` (e.g. 6.2 + 6.2-AT)."""
        canon = canonicalize_section_id(canonical_id)
        out: list[Rule] = []
        for sub in self.canonical_groups.get(canon, ()):
            out.extend(self.rules_by_section.get(sub.section_id, ()))
        return tuple(out)


def load_papers(papers_path: str = paths.POSITION_PAPERS) -> tuple[PositionPaper, ...]:
    """Load the 12 NBIM position papers without empirical section/rule mappings."""
    with open(papers_path, encoding="utf-8") as handle:
        raw = json.load(handle)
    papers = tuple(
        PositionPaper(
            slug=str(item["slug"]),
            title=str(item["title"]),
            url=str(item["url"]),
            position=str(item["position"]),
            text=str(item["text"]),
        )
        for item in raw
    )
    assert_no_avledet(papers)
    return papers


def load_corpus(
    guidelines_path: str = paths.GUIDELINES,
    papers_path: str = paths.POSITION_PAPERS,
    include_papers: bool = True,
) -> PolicyCorpus:
    """Load NBIM guidelines and optionally position papers, strictly dropping ``avledet``."""
    with open(guidelines_path, encoding="utf-8") as handle:
        raw = json.load(handle)

    principles = tuple(
        Principle(
            id=str(p["id"]),
            title=str(p["tittel"]),
            page=int(p["side"]),
            text=str(p["tekst"]),
        )
        for p in raw["prinsipper"]
    )

    subsections = tuple(
        Subsection(
            section_id=str(u["id"]),
            canonical_section_id=canonicalize_section_id(str(u["id"])),
            pillar=str(u["pilar"]),
            section=str(u["seksjon"]),
            title=str(u["tittel"]),
            page=int(u["side"]),
            intro=tuple(str(s) for s in u.get("innledning", [])),
        )
        for u in raw["underseksjoner"]
    )

    # Explicitly select ONLY id, underseksjon, side, tekst; never read or copy avledet.
    rules = tuple(
        Rule(
            id=str(r["id"]),
            section_id=str(r["underseksjon"]),
            canonical_section_id=canonicalize_section_id(str(r["underseksjon"])),
            page=int(r["side"]),
            text=str(r["tekst"]),
        )
        for r in raw["regler"]
    )

    papers = load_papers(papers_path) if include_papers else ()

    subsections_by_id = {u.section_id: u for u in subsections}
    rules_by_id = {r.id: r for r in rules}
    rules_by_section: dict[str, list[Rule]] = {u.section_id: [] for u in subsections}
    for rule in rules:
        rules_by_section[rule.section_id].append(rule)

    canonical_groups_mut: dict[str, list[Subsection]] = {}
    for sub in subsections:
        canonical_groups_mut.setdefault(sub.canonical_section_id, []).append(sub)

    corpus = PolicyCorpus(
        principles=principles,
        subsections=subsections,
        rules=rules,
        papers=papers,
        subsections_by_id=subsections_by_id,
        rules_by_id=rules_by_id,
        rules_by_section={k: tuple(v) for k, v in rules_by_section.items()},
        canonical_sections=tuple(canonical_groups_mut.keys()),
        canonical_groups={k: tuple(v) for k, v in canonical_groups_mut.items()},
    )
    return corpus


def format_quote(item_id: str, corpus: PolicyCorpus) -> str:
    """Return verbatim readability-standard quote for a principle, subsection, or rule."""
    clean_id = item_id.removeprefix("GVG ").strip()
    principles_by_id = {p.id: p for p in corpus.principles}
    if clean_id in principles_by_id:
        p = principles_by_id[clean_id]
        return f'GVG {p.id} {p.title}, page {p.page}: "{p.text}"'
    if clean_id in corpus.subsections_by_id:
        u = corpus.subsections_by_id[clean_id]
        if not u.intro_text:
            return ""
        return f'GVG {u.section_id} {u.title}, page {u.page}: "{u.intro_text}"'
    if clean_id in corpus.rules_by_id:
        r = corpus.rules_by_id[clean_id]
        return f'GVG {r.id}, page {r.page}: "{r.text}"'
    return ""


def quote_ids(ids: Sequence[str], corpus: PolicyCorpus) -> str:
    """Return ``" | "``-joined verbatim quotes for unique IDs in order."""
    parts: list[str] = []
    for item_id in dict.fromkeys(ids):
        formatted = format_quote(item_id, corpus)
        if formatted:
            parts.append(formatted)
    return " | ".join(parts)
