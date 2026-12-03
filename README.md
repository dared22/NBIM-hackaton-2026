# NBIM Voting Agent — Case 1 (Hybrid RAG + Jev v2 + Gated Judge)

Decision-support agent that recommends `FOR`, `MOT`, or `AVSTÅ` for NBIM shareholder meeting proposals, cites the deciding NBIM Global Voting Guideline verbatim with page numbers, estimates calibrated confidence, and routes uncertain or flagged proposals to human review. It never submits votes.

## Quick start

Use Python 3.10+ from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py predict
python run.py dashboard
```

- `python run.py predict` replays the frozen `< 2026` Hybrid RAG + Jev v2 + gated Haiku 5.5 pipeline **completely offline** (zero API calls), prints terminal summary tables, and writes:
  - `data/outputs/decisions_2026.csv` (`1,539` proposals)
  - `data/outputs/dashboard/predictions_main.csv` (Streamlit dashboard schema)
- `python run.py dashboard` launches the Norwegian Streamlit interface (`src/dashboard.py`).
- `python run.py eval --offline` runs the Stage 1 pure-text retrieval ablation plus strictly chronological 2025 validation and 2026 holdout evaluation.

## Architecture

Every model, stacker, threshold, abstain market, vocabulary, and citation ranker for target year `Y` is trained strictly chronologically on years `< Y` with zero same-day, current-row, or future leakage.

```mermaid
flowchart TD
    A[Proposal + board rec + pre-meeting facts] --> B[Prompt-injection & wording guardrails]
    A --> R[Pure-text TF-IDF RAG Top-8 over GVG + papers]
    H[Strictly < date NBIM vote & rationale history] --> M[Split chronological logistic base head]
    F[Deterministic board, wording & market rules] --> M
    R --> J[Cached Jev v2 reranker: typesafe/jev-1.14]
    H --> J
    F --> J
    M --> G{High-risk gate: p_base >= 0.05 or rule/fact}
    G -- yes --> K[Gated cross-model judge: claude-haiku-5.5]
    G -- no --> S[OOF log-odds stacker + routing thresholds]
    K --> S
    B --> S
    J --> C[Learned CitationRanker + Jev v2 fusion]
    R --> C
    S --> O[decisions_2026.csv + Streamlit dashboard]
    C --> O
```

### Key components

1. **Pure-Text Policy RAG (`src/rag/corpus.py`, `src/rag/retriever.py`)**:
   - Indexes NBIM's 2025 Global Voting Guidelines (`data/policy/guidelines_2025.json`) and position papers (`data/policy/position_papers.json`), strictly excluding any `avledet` metadata.
   - Anonymizes issuer and nominee names and retrieves the Top-8 candidate canonical GVG sections (`89.3%` R@8 on 2025, `88.9%` R@8 on 2026).
2. **Cached Jev v2 Reranker (`src/rag/jev.py`)**:
   - Calls `typesafe/jev-1.14` over the Top-8 retrieved guidelines, sanitized pre-meeting facts, deterministic rule findings, and anonymized strictly `< meeting_date` company history (`data/evidence/assessments/rag_jev_v2_cache.jsonl`).
3. **Chronological Split Base Head + Gated Judge (`src/rag/pipeline.py`, `src/rag/judge_gate.py`)**:
   - Combines historical voting features, pre-meeting SEC/EDINET/DART facts, deterministic rules, and cached assessments via a split logistic model, then stacks a gated `anthropic/claude-haiku-5.5` judge (`data/evidence/assessments/rag_haiku_judge_cache.jsonl`) via 5-fold `StratifiedGroupKFold` OOF (`ridge = 10.0`).
   - Uses a board-recommendation-aware automation floor (`low_thr_mot`, tuned on `< Y` OOF) for `mgmt_rec == "MOT"` proposals, and routes security flags, missing recommendations, unbacked opposition, untrusted rules, and uncertain proposals to human review.
4. **Fused Citation Ranker (`src/rag/pipeline.py`)**:
   - Combines pure-text RAG scores, deterministic rules, strictly `< date` rationale priors, and Jev v2 `section_probs` (`alpha_jev_cit = 0.15`) to select and quote the deciding GVG section verbatim with page numbers (citing voting principle `P.1` for automatic board support).

## 2026 Holdout Results (`1,539` proposals, frozen `< 2026`)

| Metric | 2026 Holdout |
|---|---:|
| All suggestions `MOT` (P / R / F1) | `56.9% / 56.1% / 56.5%` (`37 TP / 28 FP / 29 FN`) |
| Automatic only `MOT` (P / R / F1) | `70.5% / 47.0% / 56.4%` (`31 TP / 13 FP / 35 FN`) |
| Routing (Automatic / Human review) | `74.6%` (`1,148`) / `25.4%` (`391`) |
| Actual `MOT` reached (`MOT` or review) | `57/66` (`86.4%`) |
| Exact top-1 `GVG` citation | `46/63` (`73.0%`) |
| Any `GVG` section cited | `54/63` (`85.7%`) |

## Refreshing caches (optional, opt-in)

Normal `predict`, `eval --offline`, and `dashboard` commands never make network requests. To populate missing cache entries with an `OPENROUTER_API_KEY` in `.env`:

```bash
python run.py refresh rag --workers 10 --spend-limit 5.0
python run.py refresh judge --through-year 2026
python run.py refresh rule-checks
```

## Repository structure

- `run.py` — CLI entry point (`predict`, `dashboard`, `eval`, `refresh`).
- `src/rag/` — Hybrid RAG corpus, retriever, Jev v2 reranker, gated Haiku 5.5 judge, pipeline, and evaluator.
- `src/models/` — Chronological vote-history model (`history.py`), logistic fitting/metrics (`scoring.py`), and shared per-year feature assembly (`combined.py`).
- `src/rules/` — Guardrails (`guardrails.py`), US director rules (`board.py`, `directors.py`), and proposal wording / country rules (`policy.py`).
- `src/evidence/` — Cached assessment loaders and OpenRouter HTTP transport (`http.py`, `fetch_board_facts.py`, `judge.py`, `rule_check.py`).
- `src/outputs.py`, `src/dashboard.py`, `src/data.py` — CSV/dashboard exporters, Streamlit UI, and path definitions.

## Verification

```bash
python -m unittest discover -s tests
ruff check run.py src tests
ruff format --check run.py src tests
vulture run.py src tests --min-confidence 100
```
