"""Commands for replaying hybrid RAG predictions, opening the dashboard, and refreshing caches."""

import argparse
import subprocess
import sys
from pathlib import Path

from src.data import ROOT


def predict(output_dir: Path) -> None:
    from src.outputs import write_outputs
    from src.rag.pipeline import predict_2026

    predictions = predict_2026()
    write_outputs(predictions, output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="NBIM voting decision support (Hybrid RAG + Jev)")
    commands = parser.add_subparsers(dest="command", required=True)

    prediction = commands.add_parser(
        "predict", help="Replay the frozen <2026 hybrid RAG pipeline without network access"
    )
    prediction.add_argument("--output-dir", type=Path, default=Path(ROOT) / "data/outputs")

    commands.add_parser("dashboard", help="Open the Norwegian Streamlit dashboard")

    evaluation = commands.add_parser(
        "eval", help="Run Stage 1 retrieval ablation and 2025/2026 evaluation"
    )
    evaluation.add_argument("--stage", choices=("1", "all"), default="all")
    evaluation.add_argument("--offline", action="store_true")
    evaluation.add_argument("--workers", type=int, default=10)
    evaluation.add_argument("--spend-limit", type=float, default=5.0)
    evaluation.add_argument("--output-dir", type=Path, default=Path(ROOT) / "data/outputs")

    refresh = commands.add_parser("refresh", help="Refresh one cache; may contact hosted models")
    refresh.add_argument("target", choices=["rag", "judge", "rule-checks"])
    refresh.add_argument(
        "arguments", nargs=argparse.REMAINDER, help="Refresh options, such as --through-year 2026"
    )

    args = parser.parse_args()
    if args.command == "predict":
        predict(args.output_dir)
    elif args.command == "dashboard":
        script = Path(ROOT) / "src" / "dashboard.py"
        raise SystemExit(
            subprocess.call([sys.executable, "-m", "streamlit", "run", str(script)], cwd=ROOT)
        )
    elif args.command == "eval":
        from src.rag.eval import run_evaluation

        run_evaluation(
            stage=args.stage,
            offline=args.offline,
            workers=args.workers,
            spend_limit=args.spend_limit,
            output_dir=args.output_dir,
        )
    else:
        refresh_source(args.target, args.arguments)


def refresh_source(target: str, arguments: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="refresh " + target)
    if target == "judge":
        parser.add_argument("--through-year", type=int, default=2026)
    elif target == "rag":
        parser.add_argument("--workers", type=int, default=10)
        parser.add_argument("--spend-limit", type=float, default=5.0)
    options = parser.parse_args(arguments)

    if target == "rag":
        from src.rag.eval import run_evaluation

        run_evaluation(
            stage="all",
            workers=options.workers,
            spend_limit=options.spend_limit,
            offline=False,
        )
    elif target == "judge":
        from src.evidence.judge import fill

        fill(options.through_year)
    else:
        from src.evidence import rule_check as rc
        from src.models.history import read_votes

        rows = read_votes(rc.VOTES)
        sections = rc.load_guidelines()
        candidates = rc.candidate_sections(rows, sections)
        rc.fill_cache(
            [
                rc.build_request(r, candidates[r["proposal_type"]], sections)
                for r in rows
                if r["meeting_date"][:4] in {"2025", "2026"}
            ],
            rc.load_cache(),
        )


if __name__ == "__main__":
    main()
