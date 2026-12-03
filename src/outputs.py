"""CSV decisions, Streamlit dashboard exports, and terminal summary tables."""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from dataclasses import astuple
from pathlib import Path
from typing import Any

from src import data as paths
from src.data import COLUMNS as DECISION_COLUMNS
from src.data import Decision
from src.models.history import read_votes
from src.models.scoring import prf
from src.rag.corpus import canonicalize_section_id

YEAR = 2026
DOCUMENTS = paths.DOCUMENTS

DASHBOARD_COLUMNS = [
    "year",
    "meeting_date",
    "meeting_id",
    "item_no",
    "company_id",
    "company",
    "country",
    "market",
    "proposal_text",
    "proposal_type",
    "proponent",
    "mgmt_rec",
    "vote",
    "confidence",
    "confidence_basis",
    "p_combined",
    "p_base",
    "p_jev",
    "p_haiku",
    "route",
    "review_reason",
    "citation",
    "citation_source",
    "guideline_text",
    "guideline_edition",
    "reasons",
    "haiku_reason",
    "top_k_retrieved",
    "reranked_sections",
    "evidence_url",
    "document_url",
    "document_label",
    "documents",
    "nbim_vote",
    "rationale_section",
    "rationale_text",
]

FLAG_TO_DASHBOARD_CODE = {
    "security_flag": "instruction_in_text",
    "rule_needs_person": "rule_needs_person",
    "low_information": "low_confidence",
    "missing_mgmt_rec": "missing_mgmt_rec",
    "review_band": "review_band",
    "unbacked_against": "unbacked_against",
    "company_fact": "company_fact",
}

BASIS = "hybrid RAG + Jev v2 + portvakt (Haiku 5.5): stemmehistorikk, NBIMs retningslinjer og selskapsfakta"


def dashboard_review_codes(raw_codes: str) -> str:
    """Map internal review flags to stable dashboard review codes."""
    mapped: list[str] = []
    for part in (p.strip() for p in raw_codes.split(";") if p.strip()):
        code = FLAG_TO_DASHBOARD_CODE.get(part, "review_band")
        if code not in mapped:
            mapped.append(code)
    return ";".join(mapped)


def to_decision(pred: dict[str, Any]) -> Decision:
    """Convert one hybrid RAG prediction dict into a Decision record."""
    cited = str(pred.get("cited_section") or "")
    guideline = f"GVG {cited}" if cited and cited != "P.1" else ""
    decided_by = "automatic" if pred["route"] == "automatic" else "human review"
    return Decision(
        dataset="NBIM votes, hybrid RAG + Jev v2 + gated judge",
        key=f"{pred['meeting_id']}-{pred['item_no']}",
        meeting_date=str(pred["meeting_date"]),
        company=str(pred["company"]),
        proposal=str(pred["proposal_text"]),
        board_recommendation=str(pred["mgmt_rec"]),
        suggested_vote=str(pred["suggested_vote"]),
        probability_against_board=f"{float(pred['p_calibrated']):.4f}",
        band=str(pred["band"]),
        decided_by=decided_by,
        review_reason=str(pred.get("review_reason_text") or pred.get("review_reason") or ""),
        model=str(pred.get("model") or "hybrid RAG + Jev v2 + gated judge"),
        reasons=str(pred.get("reasons") or ""),
        guideline=guideline,
        guideline_text=str(pred.get("guideline_quote") or ""),
        evidence_url=str(pred.get("evidence_url") or ""),
        actual_against_board=int(pred["actual_against_board"]),
        actual_vote=str(pred["actual_vote"]),
    )


def export_dashboard(predictions: Sequence[dict[str, Any]], output_dir: Path) -> Path:
    """Write predictions_main.csv in the exact schema consumed by src/dashboard.py."""
    filed: dict[str, dict[str, str]] = {}
    if Path(DOCUMENTS).exists():
        with open(DOCUMENTS, encoding="utf-8", newline="") as handle:
            filed = {f"{r['meeting_id']}-{r['item_no']}": r for r in csv.DictReader(handle)}

    ordered = sorted(
        predictions,
        key=lambda r: (
            -float(r["p_calibrated"]),
            str(r["meeting_date"]),
            str(r["meeting_id"]),
            str(r["item_no"]),
        ),
    )

    rows: list[dict[str, Any]] = []
    for pred in ordered:
        key = f"{pred['meeting_id']}-{pred['item_no']}"
        url = str(pred.get("evidence_url") or "")
        label = "Selskapets dokument hos SEC" if url else ""
        documents: list[dict[str, Any]] = (
            [{"label": label, "url": url, "filed": "før møtet", "about": "kilde for faktaene"}]
            if url
            else []
        )
        doc = filed.get(key)
        if doc:
            documents += [x for x in json.loads(doc["documents"]) if x.get("url") != url]
            url = url or doc["document_url"]
            label = label or doc["document_label"]

        review_text = str(pred.get("review_reason_text") or "")
        reason_parts = [
            p
            for p in ([review_text] if review_text else [])
            + str(pred.get("reasons") or "").split(" | ")
            if p
        ]

        rows.append(
            {
                "year": pred["year"],
                "meeting_date": pred["meeting_date"],
                "meeting_id": pred["meeting_id"],
                "item_no": pred["item_no"],
                "company_id": pred["company_id"],
                "company": pred["company"],
                "country": pred["country"],
                "market": pred["market"],
                "proposal_text": pred["proposal_text"],
                "proposal_type": pred["proposal_type"],
                "proponent": pred["proponent"],
                "mgmt_rec": pred["mgmt_rec"],
                "vote": pred["suggested_vote"],
                "confidence": round(float(pred["confidence"]), 4),
                "confidence_basis": BASIS,
                "p_combined": round(float(pred["p_calibrated"]), 4),
                "p_base": round(float(pred["p_base"]), 4),
                "p_jev": round(float(pred["p_raw_against"]), 4),
                "p_haiku": (round(float(pred["p_haiku"]), 4) if pred.get("p_haiku") != "" else ""),
                "route": pred["route"],
                "review_reason": dashboard_review_codes(str(pred.get("review_reason") or "")),
                "citation": pred["cited_section"],
                "citation_source": pred.get("citation_source") or "rag_jev_ranker",
                "guideline_text": pred["guideline_quote"],
                "guideline_edition": "2025",
                "reasons": " | ".join(dict.fromkeys(reason_parts)),
                "haiku_reason": pred.get("haiku_reason") or "",
                "top_k_retrieved": pred.get("top_k_retrieved") or "",
                "reranked_sections": pred.get("reranked_sections") or "",
                "evidence_url": pred.get("evidence_url") or "",
                "document_url": url,
                "document_label": label,
                "documents": json.dumps(documents, ensure_ascii=False),
                "nbim_vote": pred["actual_vote"],
                "rationale_section": pred.get("rationale_section") or "",
                "rationale_text": pred.get("rationale_text") or "",
            }
        )

    out_path = output_dir / "dashboard" / "predictions_main.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=DASHBOARD_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return out_path


def write_outputs(predictions: Sequence[dict[str, Any]], output_dir: Path) -> None:
    """Write decisions_2026.csv + dashboard/predictions_main.csv and print summary tables."""
    output_dir.mkdir(parents=True, exist_ok=True)
    decisions = sorted(
        (to_decision(p) for p in predictions),
        key=lambda d: (-float(d.probability_against_board), d.meeting_date, d.key),
    )
    with (output_dir / "decisions_2026.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(DECISION_COLUMNS)
        writer.writerows(astuple(d) for d in decisions)

    export_dashboard(predictions, output_dir)
    print(console_tables(predictions))
    print(f"\nWrote predictions to {output_dir}")


def format_table(headers: list[str], rows: list[list[str]]) -> str:
    """Compact terminal table with right-aligned numbers."""
    widths = [max(len(row[i]) for row in [headers, *rows]) for i in range(len(headers))]

    def border(left: str, middle: str, right: str) -> str:
        return left + middle.join("─" * (width + 2) for width in widths) + right

    def line(row: list[str]) -> str:
        cells = [
            str(cell).ljust(widths[i]) if i == 0 else str(cell).rjust(widths[i])
            for i, cell in enumerate(row)
        ]
        return "│ " + " │ ".join(cells) + " │"

    return "\n".join(
        [
            border("┌", "┬", "┐"),
            line(headers),
            border("├", "┼", "┤"),
            *(line(row) for row in rows),
            border("└", "┴", "┘"),
        ]
    )


def console_tables(predictions: Sequence[dict[str, Any]]) -> str:
    """Summarize already-computed predictions cleanly for terminal output."""
    votes = read_votes(paths.VOTES)
    previous = {
        (r["company_id"], r["text_key"]): r["nbim_vote"]
        for r in votes
        if r["meeting_date"] < f"{YEAR}-01-01"
    }
    by_key = {f"{r['meeting_id']}-{r['item_no']}": r for r in votes}

    repeated: list[bool] = []
    for pred in predictions:
        key = f"{pred['meeting_id']}-{pred['item_no']}"
        row = by_key.get(key)
        last = (
            previous.get((row["company_id"], row["text_key"]), pred["mgmt_rec"])
            if row
            else pred["mgmt_rec"]
        )
        repeated.append(last == "MOT")

    actual = [pred["actual_vote"] == "MOT" for pred in predictions]
    methods = [
        ("All suggestions", [pred["suggested_vote"] == "MOT" for pred in predictions]),
        (
            "Automatic only",
            [
                pred["suggested_vote"] == "MOT" and pred["route"] == "automatic"
                for pred in predictions
            ],
        ),
        ("Follow board", [pred["mgmt_rec"] == "MOT" for pred in predictions]),
        ("Repeat last vote", repeated),
    ]
    quality: list[list[str]] = []
    for name, predicted in methods:
        precision, recall, f1, tp, fp, fn = prf(predicted, actual)
        quality.append(
            [
                name,
                str(sum(predicted)),
                str(tp),
                str(fp),
                str(fn),
                f"{precision:.1%}",
                f"{recall:.1%}",
                f"{f1:.1%}",
            ]
        )

    routing: list[list[str]] = []
    for label, route in [("Automatic", "automatic"), ("Human review", "human_review")]:
        group = [p for p in predictions if p["route"] == route]
        share = len(group) / len(predictions) if predictions else 0.0
        routing.append(
            [
                label,
                f"{len(group):,}",
                f"{share:.1%}",
                str(sum(p["actual_vote"] == "MOT" for p in group)),
            ]
        )

    gvg_rows = [p for p in predictions if str(p.get("rationale_section") or "").startswith("GVG ")]
    n_gvg = len(gvg_rows)
    exact_hits = sum(
        1
        for p in gvg_rows
        if canonicalize_section_id(str(p.get("cited_section") or ""))
        == canonicalize_section_id(str(p["rationale_section"]))
    )
    any_hits = sum(1 for p in gvg_rows if str(p.get("cited_section") or "") not in ("", "P.1"))
    topk_hits = sum(
        1
        for p in gvg_rows
        if canonicalize_section_id(str(p["rationale_section"]))
        in [canonicalize_section_id(s) for s in str(p.get("top_k_retrieved") or "").split("|") if s]
    )
    mot_reached = sum(
        1
        for p in predictions
        if p["actual_vote"] == "MOT"
        and (p["suggested_vote"] == "MOT" or p["route"] == "human_review")
    )
    n_mot = sum(actual)
    citation_rows = [
        [
            "Exact top-1 GVG citation",
            f"{exact_hits}/{n_gvg}",
            f"{exact_hits / n_gvg:.1%}" if n_gvg else "0.0%",
        ],
        [
            "Any GVG section cited",
            f"{any_hits}/{n_gvg}",
            f"{any_hits / n_gvg:.1%}" if n_gvg else "0.0%",
        ],
        [
            "Top-8 pure-RAG recall",
            f"{topk_hits}/{n_gvg}",
            f"{topk_hits / n_gvg:.1%}" if n_gvg else "0.0%",
        ],
        [
            "Actual MOT reached (MOT or review)",
            f"{mot_reached}/{n_mot}",
            f"{mot_reached / n_mot:.1%}" if n_mot else "0.0%",
        ],
    ]

    return "\n\n".join(
        [
            f"{YEAR} predictions (Hybrid RAG + Jev v2 + Gated Judge) · {len(predictions):,} proposals",
            "MOT vote quality\n"
            + format_table(
                ["Method", "Pred. MOT", "TP", "FP", "FN", "Precision", "Recall", "F1"], quality
            ),
            "Review routing\n"
            + format_table(["Route", "Proposals", "Share", "Actual MOT"], routing),
            "Guideline citation & coverage\n"
            + format_table(["Metric", "Hits", "Rate"], citation_rows),
        ]
    )
