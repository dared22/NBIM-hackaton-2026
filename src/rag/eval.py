"""Two-stage evaluation runner and head-to-head report generator for the hybrid RAG + Jev pipeline."""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from src import data as paths
from src.evidence import rule_check as rc
from src.models import combined as cm
from src.models import history as bm
from src.models import scoring
from src.rag import jev, judge_gate, pipeline
from src.rag.corpus import canonicalize_section_id, load_corpus
from src.rag.retriever import (
    PolicyRetriever,
    PreMeetingFactStore,
    _format_ablation_report,
    run_stage1_ablation,
)
from src.rules import board as br
from src.rules import policy as pol

OUTPUT_DIR = Path(paths.OUTPUTS)

PREDICTION_COLUMNS = [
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
    "suggested_vote",
    "actual_vote",
    "actual_against_board",
    "p_raw_against",
    "p_any_rule",
    "p_base",
    "p_haiku",
    "p_calibrated",
    "p_review",
    "confidence",
    "band",
    "route",
    "review_reason",
    "cited_section",
    "guideline_quote",
    "haiku_reason",
    "deciding_choice",
    "top_k_retrieved",
    "reranked_sections",
    "jev_reranked_sections",
    "rationale_section",
]


def compute_prediction_metrics(predictions: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute exact MOT, routing, and GVG citation metrics."""
    n = len(predictions)
    actual_mot = [p["actual_vote"] == "MOT" for p in predictions]
    n_mot = sum(actual_mot)
    n_against = sum(1 for p in predictions if int(p.get("actual_against_board", 0)) == 1)

    pred_all = [p["suggested_vote"] == "MOT" for p in predictions]
    p_all, r_all, f1_all, tp_all, fp_all, fn_all = scoring.prf(pred_all, actual_mot)

    pred_auto = [p["suggested_vote"] == "MOT" and p["route"] == "automatic" for p in predictions]
    p_auto, r_auto, f1_auto, tp_auto, fp_auto, fn_auto = scoring.prf(pred_auto, actual_mot)

    auto_rows = [p for p in predictions if p["route"] == "automatic"]
    rev_rows = [p for p in predictions if p["route"] == "human_review"]
    mot_reached = sum(
        1
        for p in predictions
        if p["actual_vote"] == "MOT"
        and (p["suggested_vote"] == "MOT" or p["route"] == "human_review")
    )

    gvg_rows = [p for p in predictions if str(p.get("rationale_section") or "").startswith("GVG ")]
    n_gvg = len(gvg_rows)
    exact_hits = 0
    any_gvg_hits = 0
    topk_hits = 0
    cond_rerank_hits = 0
    cond_cited_hits = 0
    jev_raw_top1_hits = 0

    for p in gvg_rows:
        gt = canonicalize_section_id(str(p["rationale_section"]))
        cited = str(p.get("cited_section") or "")
        cited_canon = canonicalize_section_id(cited) if cited else ""
        if cited_canon == gt:
            exact_hits += 1
        if cited not in ("", "P.1"):
            any_gvg_hits += 1

        topk = [
            canonicalize_section_id(s) for s in str(p.get("top_k_retrieved") or "").split("|") if s
        ]
        reranked = [
            canonicalize_section_id(s)
            for s in str(p.get("reranked_sections") or "").split("|")
            if s
        ]
        jev_reranked = [
            canonicalize_section_id(s)
            for s in str(p.get("jev_reranked_sections") or "").split("|")
            if s
        ]
        if jev_reranked and jev_reranked[0] == gt:
            jev_raw_top1_hits += 1
        if gt in topk:
            topk_hits += 1
            if reranked and reranked[0] == gt:
                cond_rerank_hits += 1
            if cited_canon == gt:
                cond_cited_hits += 1

    return {
        "n_proposals": n,
        "n_actual_mot": n_mot,
        "n_actual_against_board": n_against,
        "mot_all": {
            "pred_mot": sum(pred_all),
            "tp": tp_all,
            "fp": fp_all,
            "fn": fn_all,
            "precision": p_all,
            "recall": r_all,
            "f1": f1_all,
        },
        "mot_auto": {
            "pred_mot": sum(pred_auto),
            "tp": tp_auto,
            "fp": fp_auto,
            "fn": fn_auto,
            "precision": p_auto,
            "recall": r_auto,
            "f1": f1_auto,
        },
        "routing": {
            "automatic_count": len(auto_rows),
            "automatic_share": len(auto_rows) / n if n else 0.0,
            "human_review_count": len(rev_rows),
            "human_review_share": len(rev_rows) / n if n else 0.0,
            "automatic_mot_count": sum(1 for p in auto_rows if p["actual_vote"] == "MOT"),
            "human_review_mot_count": sum(1 for p in rev_rows if p["actual_vote"] == "MOT"),
            "mot_reached_count": mot_reached,
            "mot_reached_share": mot_reached / n_mot if n_mot else 0.0,
        },
        "gvg_citation": {
            "n_gvg": n_gvg,
            "exact_top1_hits": exact_hits,
            "exact_top1_acc": exact_hits / n_gvg if n_gvg else 0.0,
            "any_gvg_hits": any_gvg_hits,
            "any_gvg_acc": any_gvg_hits / n_gvg if n_gvg else 0.0,
            "topk_retrieved_hits": topk_hits,
            "topk_retrieved_acc": topk_hits / n_gvg if n_gvg else 0.0,
            "conditional_rerank_hits": cond_rerank_hits,
            "conditional_rerank_acc": cond_rerank_hits / topk_hits if topk_hits else 0.0,
            "conditional_cited_hits": cond_cited_hits,
            "conditional_cited_acc": cond_cited_hits / topk_hits if topk_hits else 0.0,
            "jev_raw_top1_hits": jev_raw_top1_hits,
            "jev_raw_top1_acc": jev_raw_top1_hits / n_gvg if n_gvg else 0.0,
        },
    }


def write_predictions_csv(predictions: Sequence[dict[str, Any]], path: Path) -> None:
    """Write prototype predictions CSV cleanly under ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(
        predictions,
        key=lambda r: (
            -float(r["p_calibrated"]),
            str(r["meeting_date"]),
            str(r["meeting_id"]),
            str(r["item_no"]),
        ),
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PREDICTION_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for row in ordered:
            writer.writerow({col: row.get(col, "") for col in PREDICTION_COLUMNS})


def format_evaluation_report(
    stage1_results: list[dict[str, Any]],
    metrics_2025: dict[str, Any],
    metrics_2026: dict[str, Any],
    params_2025: pipeline.HybridParams,
    params_2026: pipeline.HybridParams,
    jev_stats: dict[str, Any],
    judge_stats: dict[str, Any],
    *,
    top_k: int = jev.TOP_K,
) -> str:
    """Build reproducible Markdown head-to-head evaluation report."""
    lines: list[str] = [
        "# Hybrid RAG + Cached Jev (`typesafe/jev-1.14`) + Gated Judge Evaluation Report",
        "",
        "## 1. Stage 1: Offline Pure-Text Retrieval Ablation (Zero `avledet`)",
        "",
        "Selected Stage 2 configuration (chosen on 2025 validation): "
        f"`guidelines_plus_papers + with_premeeting_facts`, `top_k = {top_k}`.",
        "",
        "| Year | Configuration | n | R@1 | R@3 | R@5 | R@8 | MRR |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in stage1_results:
        rec = r["recall_at_k"]
        lines.append(
            f"| {r['year']} | {r['config']} | {r['n']} | "
            f"{rec[1]:.1%} | {rec[3]:.1%} | {rec[5]:.1%} | {rec[8]:.1%} | {r['mrr']:.3f} |"
        )

    def _fmt_prf(m: dict[str, Any]) -> str:
        return (
            f"{m['precision']:.1%} / {m['recall']:.1%} / {m['f1']:.1%} "
            f"({m['tp']} TP / {m['fp']} FP / {m['fn']} FN)"
        )

    def _fmt_route(m: dict[str, Any]) -> str:
        rt = m["routing"]
        return (
            f"{rt['automatic_share']:.1%} ({rt['automatic_count']:,}) / "
            f"{rt['human_review_share']:.1%} ({rt['human_review_count']:,})"
        )

    def _fmt_gvg_exact(m: dict[str, Any]) -> str:
        g = m["gvg_citation"]
        return f"{g['exact_top1_hits']}/{g['n_gvg']} ({g['exact_top1_acc']:.1%})"

    def _fmt_gvg_any(m: dict[str, Any]) -> str:
        g = m["gvg_citation"]
        return f"{g['any_gvg_hits']}/{g['n_gvg']} ({g['any_gvg_acc']:.1%})"

    lines.extend(
        [
            "",
            "## 2. Stage 2: Chronological 2025 Validation vs Frozen 2026 Holdout",
            "",
            "| Metric | 2025 Validation (Trained <2025) | 2026 Holdout (Frozen <2026) |",
            "|---|---:|---:|",
            f"| Proposals / Actual MOT | {metrics_2025['n_proposals']:,} / {metrics_2025['n_actual_mot']} | "
            f"{metrics_2026['n_proposals']:,} / {metrics_2026['n_actual_mot']} |",
            f"| All suggestions MOT (P / R / F1) | {_fmt_prf(metrics_2025['mot_all'])} | "
            f"{_fmt_prf(metrics_2026['mot_all'])} |",
            f"| Automatic only MOT (P / R / F1) | {_fmt_prf(metrics_2025['mot_auto'])} | "
            f"{_fmt_prf(metrics_2026['mot_auto'])} |",
            f"| Routing (Automatic / Human review) | {_fmt_route(metrics_2025)} | "
            f"{_fmt_route(metrics_2026)} |",
            f"| Actual MOT reached (MOT or review) | "
            f"{metrics_2025['routing']['mot_reached_count']}/{metrics_2025['n_actual_mot']} "
            f"({metrics_2025['routing']['mot_reached_share']:.1%}) | "
            f"{metrics_2026['routing']['mot_reached_count']}/{metrics_2026['n_actual_mot']} "
            f"({metrics_2026['routing']['mot_reached_share']:.1%}) |",
            f"| Exact top-1 GVG citation | {_fmt_gvg_exact(metrics_2025)} | "
            f"{_fmt_gvg_exact(metrics_2026)} |",
            f"| Any GVG section cited (`!= ''` & `!= 'P.1'`) | {_fmt_gvg_any(metrics_2025)} | "
            f"{_fmt_gvg_any(metrics_2026)} |",
            "",
            f"## 3. Retrieval & Reranking Diagnostics (GVG Proposals, Top-{top_k})",
            "",
            "| Diagnostic | 2025 Validation | 2026 Holdout |",
            "|---|---:|---:|",
            f"| Top-{top_k} retrieved GVG hit rate | "
            f"{metrics_2025['gvg_citation']['topk_retrieved_hits']}/{metrics_2025['gvg_citation']['n_gvg']} "
            f"({metrics_2025['gvg_citation']['topk_retrieved_acc']:.1%}) | "
            f"{metrics_2026['gvg_citation']['topk_retrieved_hits']}/{metrics_2026['gvg_citation']['n_gvg']} "
            f"({metrics_2026['gvg_citation']['topk_retrieved_acc']:.1%}) |",
            f"| Standalone Jev v2 raw top-1 GVG accuracy | "
            f"{metrics_2025['gvg_citation']['jev_raw_top1_hits']}/{metrics_2025['gvg_citation']['n_gvg']} "
            f"({metrics_2025['gvg_citation']['jev_raw_top1_acc']:.1%}) | "
            f"{metrics_2026['gvg_citation']['jev_raw_top1_hits']}/{metrics_2026['gvg_citation']['n_gvg']} "
            f"({metrics_2026['gvg_citation']['jev_raw_top1_acc']:.1%}) |",
            f"| Conditional fused top-1 accuracy (when in top-{top_k}) | "
            f"{metrics_2025['gvg_citation']['conditional_rerank_hits']}/{metrics_2025['gvg_citation']['topk_retrieved_hits']} "
            f"({metrics_2025['gvg_citation']['conditional_rerank_acc']:.1%}) | "
            f"{metrics_2026['gvg_citation']['conditional_rerank_hits']}/{metrics_2026['gvg_citation']['topk_retrieved_hits']} "
            f"({metrics_2026['gvg_citation']['conditional_rerank_acc']:.1%}) |",
            f"| Conditional cited GVG accuracy (when in top-{top_k}) | "
            f"{metrics_2025['gvg_citation']['conditional_cited_hits']}/{metrics_2025['gvg_citation']['topk_retrieved_hits']} "
            f"({metrics_2025['gvg_citation']['conditional_cited_acc']:.1%}) | "
            f"{metrics_2026['gvg_citation']['conditional_cited_hits']}/{metrics_2026['gvg_citation']['topk_retrieved_hits']} "
            f"({metrics_2026['gvg_citation']['conditional_cited_acc']:.1%}) |",
            "",
            "## 4. Strictly Chronological Parameters & Cache Summary",
            "",
            f"- **RAG reranker**: `{jev.MODEL}` via `/api/alpha/decisions` (Top-{top_k} pure-text RAG + pre-meeting facts + anonymized `< date` history)",
            f"- **Gated cross-model judge**: `{judge_gate.MODEL}` on high-risk funnel (`p_base >= {judge_gate.GATE_FLOOR}` or rule/fact)",
            f"- **2025 params (fitted on <2025)**: `t_against = {params_2025.t_against:.4f}`, "
            f"`low_thr_for = {params_2025.low_thr_for:.2f}`, `low_thr_mot = {params_2025.low_thr_mot:.2f}`, "
            f"`alpha_jev_cit = {params_2025.alpha_jev_cit:.2f}`, "
            f"`stack_weights = {[round(w, 3) for w in (params_2025.stack_weights or ())]}`",
            f"- **2026 params (frozen on <2026)**: `t_against = {params_2026.t_against:.4f}`, "
            f"`low_thr_for = {params_2026.low_thr_for:.2f}`, `low_thr_mot = {params_2026.low_thr_mot:.2f}`, "
            f"`alpha_jev_cit = {params_2026.alpha_jev_cit:.2f}`, "
            f"`stack_weights = {[round(w, 3) for w in (params_2026.stack_weights or ())]}`",
            f"- **Cache run summary**: Jev new calls={jev_stats.get('completed', 0)} "
            f"(${jev_stats.get('cost', 0.0):.4f}); "
            f"Gated judge new calls={judge_stats.get('completed', 0)} "
            f"(${judge_stats.get('cost', 0.0):.4f})",
            "",
        ]
    )
    return "\n".join(lines)


def run_evaluation(
    *,
    stage: str = "all",
    preflight: int = 0,
    workers: int = 10,
    spend_limit: float = 5.0,
    max_calls: int = 0,
    offline: bool = False,
    top_k: int = jev.TOP_K,
    cache_path: str = jev.CACHE,
    judge_cache_path: str = judge_gate.CACHE,
    output_dir: Path = OUTPUT_DIR,
    votes_path: str = paths.VOTES,
) -> dict[str, Any]:
    """Execute Stage 1 and Stage 2 hybrid RAG + Jev + gated judge evaluation."""
    fact_store = PreMeetingFactStore()
    stage1_results = run_stage1_ablation(
        years=(2025, 2026), fact_store=fact_store, votes_path=votes_path
    )
    print(_format_ablation_report(stage1_results))

    if stage == "1":
        return {"stage": "1", "stage1": stage1_results}

    corpus = load_corpus(include_papers=True)
    retriever = PolicyRetriever(corpus=corpus, include_papers=True)
    all_rows = bm.read_votes(votes_path)
    history_ctx_map = jev.build_chronological_history_context(all_rows)
    directors = {(r["meeting_id"], r["item_no"]): r for r in br.load_scored()}
    worded = {(r["meeting_id"], r["item_no"]): r for r in pol.load_scored() if r["rules"]}
    state = cm.RunState()
    sections = rc.load_guidelines()
    cand = rc.candidate_sections(all_rows, sections)
    rc_cache = rc.load_cache()

    data_by_year = pipeline.prepare_year_data(
        all_rows,
        list(range(pipeline.FIRST_YEAR, 2027)),
        directors,
        worded,
        state,
        cand,
        sections,
        rc_cache,
    )
    base_fits = {
        yr: pipeline.fit_split_logistic(data_by_year, list(range(pipeline.FIRST_YEAR, yr)))
        for yr in (2024, 2025, 2026)
    }

    jev_items: list[tuple[dict[str, Any], dict[str, Any]]] = []
    judge_items: list[tuple[dict[str, Any], list[str]]] = []
    for yr in (2024, 2025, 2026):
        rw, jw = base_fits[yr]
        for row in data_by_year[yr]:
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
            meta = {
                "key": f"{row['meeting_id']}-{row['item_no']}",
                "year": str(yr),
                "proposal_type": row["proposal_type"],
            }
            jev_items.append((meta, body))

            p_base = pipeline.predict_split_probability(
                rw, jw, row["xc"], row["has_cf"], row["rc_p"]
            )
            if judge_gate.is_gated(
                p_base, row.get("director"), row.get("worded"), row.get("country_fact")
            ):
                h_body, valid_secs = judge_gate.build_request(
                    row,
                    retrieval,
                    facts,
                    corpus,
                    history_ctx=history_ctx_map.get(key),
                    rule_findings=findings,
                )
                judge_items.append((h_body, valid_secs))

    jev_cache = jev.load_cache(cache_path)
    jev_stats = jev.fill_cache(
        jev_items,
        cache=jev_cache,
        cache_path=cache_path,
        workers=workers,
        spend_limit=spend_limit,
        max_calls=max_calls,
        preflight=preflight,
        offline=offline,
    )

    if preflight > 0:
        print()
        print(jev.summarize_preflight(jev_stats, len(jev_items)))
        return {"stage": "preflight", "stage1": stage1_results, "cache_stats": jev_stats}

    haiku_cache = judge_gate.load_cache(judge_cache_path)
    judge_stats = judge_gate.fill_cache(
        judge_items,
        cache=haiku_cache,
        cache_path=judge_cache_path,
        workers=workers,
        spend_limit=spend_limit,
        offline=offline,
    )

    eval_out = pipeline.evaluate_2025_and_2026(
        all_rows,
        retriever,
        fact_store,
        corpus,
        jev_cache,
        haiku_cache,
        top_k=top_k,
    )

    preds_2025 = eval_out["predictions_2025"]
    preds_2026 = eval_out["predictions_2026"]
    params_2025 = eval_out["params_2025"]
    params_2026 = eval_out["params_2026"]

    metrics_2025 = compute_prediction_metrics(preds_2025)
    metrics_2026 = compute_prediction_metrics(preds_2026)

    output_dir.mkdir(parents=True, exist_ok=True)
    write_predictions_csv(preds_2025, output_dir / "predictions_2025.csv")
    write_predictions_csv(preds_2026, output_dir / "predictions_2026.csv")

    report = format_evaluation_report(
        stage1_results,
        metrics_2025,
        metrics_2026,
        params_2025,
        params_2026,
        jev_stats,
        judge_stats,
        top_k=top_k,
    )

    payload = {
        "model": jev.MODEL,
        "judge_model": judge_gate.MODEL,
        "top_k": top_k,
        "stage1": stage1_results,
        "params_2025": asdict(params_2025),
        "params_2026": asdict(params_2026),
        "metrics_2025": metrics_2025,
        "metrics_2026": metrics_2026,
        "jev_cache_stats": jev_stats,
        "judge_cache_stats": judge_stats,
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print()
    print(report)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Stage 1 + Stage 2 hybrid RAG + Jev + gated judge evaluation."
    )
    parser.add_argument("--stage", choices=("1", "all"), default="all")
    parser.add_argument("--preflight", type=int, default=0)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--spend-limit", type=float, default=5.0)
    parser.add_argument("--max-calls", type=int, default=0)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--top-k", type=int, default=jev.TOP_K)
    parser.add_argument("--cache", type=str, default=jev.CACHE)
    parser.add_argument("--judge-cache", type=str, default=judge_gate.CACHE)
    parser.add_argument("--output-dir", type=str, default=str(OUTPUT_DIR))
    args = parser.parse_args()

    run_evaluation(
        stage=args.stage,
        preflight=args.preflight,
        workers=args.workers,
        spend_limit=args.spend_limit,
        max_calls=args.max_calls,
        offline=args.offline,
        top_k=args.top_k,
        cache_path=args.cache,
        judge_cache_path=args.judge_cache,
        output_dir=Path(args.output_dir),
    )


if __name__ == "__main__":
    main()
