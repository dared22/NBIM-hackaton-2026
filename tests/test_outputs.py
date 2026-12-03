"""Regression checks for prediction exports and deterministic replay."""

import contextlib
import csv
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src import outputs as ex
from tests.support import get_outputs


class DashboardExportTests(unittest.TestCase):
    """Hybrid RAG decisions exported in the column layout read by src/dashboard.py."""

    @classmethod
    def setUpClass(cls):
        with open(
            get_outputs() / "dashboard/predictions_main.csv", encoding="utf-8", newline=""
        ) as f:
            cls.rows = list(csv.DictReader(f))
        with open(get_outputs() / "decisions_2026.csv", encoding="utf-8", newline="") as f:
            cls.decisions = {d["key"]: d for d in csv.DictReader(f)}

    def test_every_decision_is_there_with_the_same_vote_and_route(self):
        self.assertEqual(len(self.rows), len(self.decisions))
        self.assertEqual(len(self.rows), 1539)
        for r in self.rows:
            d = self.decisions[f"{r['meeting_id']}-{r['item_no']}"]
            self.assertEqual(r["vote"], d["suggested_vote"])
            self.assertEqual(r["route"] == "human_review", d["decided_by"] == "human review")
            self.assertEqual(r["route"] == "human_review", bool(r["review_reason"]))

    def test_the_fields_have_the_form_the_dashboard_reads(self):
        codes = set(ex.FLAG_TO_DASHBOARD_CODE.values())
        for r in self.rows:
            self.assertEqual(list(r), ex.DASHBOARD_COLUMNS)
            self.assertTrue(set(r["review_reason"].split(";")) <= codes | {""}, r["review_reason"])
            self.assertTrue(0 <= float(r["confidence"]) <= 1 and 0 <= float(r["p_combined"]) <= 1)
            self.assertIsInstance(json.loads(r["documents"]), list)
            self.assertIn(r["vote"], ("FOR", "MOT", "AVSTÅ", ""))
            self.assertTrue(bool(r["citation"]))
            self.assertIn(", page ", r["guideline_text"])

    def test_the_document_links_hold_no_answer(self):
        with open(ex.DOCUMENTS, encoding="utf-8") as f:
            text = f.read().lower()
        self.assertEqual(
            text.split("\n")[0], "meeting_id,item_no,document_url,document_label,documents"
        )
        for word in ("nbim_vote", "against_board", "rationale", "voted"):
            self.assertNotIn(word, text)
        self.assertGreater(sum(1 for r in self.rows if r["document_url"]), 500)

    def test_review_reasons_are_mapped_to_dashboard_codes(self):
        self.assertEqual(
            ex.dashboard_review_codes("review_band;low_information"),
            "review_band;low_confidence",
        )
        self.assertEqual(ex.dashboard_review_codes("security_flag"), "instruction_in_text")
        self.assertEqual(ex.dashboard_review_codes(""), "")


class ReplayTests(unittest.TestCase):
    def test_2026_decisions_remain_deterministic(self):
        with (get_outputs() / "decisions_2026.csv").open(newline="", encoding="utf-8") as handle:
            rows = sorted(csv.DictReader(handle), key=lambda r: r["key"])
        self.assertEqual(len(rows), 1539)
        actual = hashlib.sha256(
            json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        self.assertEqual(actual, "23e633fd5fa3212a65d8f87aafc11eb1f295143f5411f4f573e7c19f48038f82")
        self.assertFalse(list(get_outputs().glob("*.md")))


class OutputGenerationTests(unittest.TestCase):
    def _sample_pred(self, key: str, actual: str, route: str) -> dict:
        mid, item = key.split("-")
        return {
            "year": 2026,
            "meeting_date": "2026-05-01",
            "meeting_id": mid,
            "item_no": item,
            "company_id": "c",
            "company": "Example Corp.",
            "country": "United States",
            "market": "DM",
            "proposal_text": "Elect Director",
            "proposal_type": "DIRECTOR_ELECTION",
            "proponent": "Management",
            "mgmt_rec": "FOR",
            "suggested_vote": "MOT",
            "actual_vote": actual,
            "actual_against_board": 1 if actual == "MOT" else 0,
            "p_raw_against": 0.7,
            "p_base": 0.7,
            "p_haiku": 0.75,
            "p_calibrated": 0.72,
            "confidence": 0.72,
            "band": "likely AGAINST board",
            "route": route,
            "review_reason": "" if route == "automatic" else "review_band",
            "review_reason_text": "" if route == "automatic" else "the model is unsure",
            "model": "hybrid RAG",
            "reasons": "rule matched",
            "cited_section": "1.1",
            "citation_source": "rag_jev_ranker",
            "guideline_quote": 'GVG 1.1 Independence of the board, page 5: "quote"',
            "evidence_url": "",
            "haiku_reason": "ok",
            "top_k_retrieved": "1.1|2.1",
            "reranked_sections": "1.1|2.1",
            "rationale_section": "GVG 1.1" if actual == "MOT" else "",
            "rationale_text": "",
        }

    def test_prediction_writes_csv_and_console_tables_without_markdown_reports(self):
        pred = self._sample_pred("m-1", "MOT", "automatic")
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            with (
                patch("src.outputs.export_dashboard") as export,
                contextlib.redirect_stdout(io.StringIO()) as terminal,
            ):
                ex.write_outputs([pred], output)
            self.assertTrue((output / "decisions_2026.csv").is_file())
            self.assertEqual(list(output.glob("*.md")), [])
            self.assertIn("MOT vote quality", terminal.getvalue())
            self.assertIn("Review routing", terminal.getvalue())
            self.assertIn("Guideline citation & coverage", terminal.getvalue())
            self.assertIn("┌", terminal.getvalue())
            self.assertNotIn("###", terminal.getvalue())
            self.assertTrue(terminal.getvalue().endswith(f"Wrote predictions to {output}\n"))
            export.assert_called_once_with([pred], output)

    def test_console_metrics_count_reviewed_votes_and_freeze_baseline_history(self):
        preds = [
            self._sample_pred("new-1", "MOT", "automatic"),
            self._sample_pred("new-2", "MOT", "human_review"),
            self._sample_pred("new-3", "FOR", "automatic"),
        ]
        votes = [
            {
                "meeting_id": "old",
                "item_no": "1",
                "company_id": "c",
                "text_key": "one",
                "meeting_date": "2025-01-01",
                "nbim_vote": "MOT",
            }
        ] + [
            {
                "meeting_id": "new",
                "item_no": str(i),
                "company_id": "c",
                "text_key": key,
                "meeting_date": "2026-01-01",
                "nbim_vote": "FOR",
            }
            for i, key in enumerate(["one", "two", "three"], 1)
        ]
        with patch("src.outputs.read_votes", return_value=votes):
            before = ex.console_tables(preds)
            automatic = next(line for line in before.splitlines() if "Automatic only" in line)
            self.assertEqual(automatic.count("50.0%"), 3)
            baseline = next(line for line in before.splitlines() if "Repeat last vote" in line)
            self.assertIn("100.0%", baseline)
            self.assertIn("50.0%", baseline)
            for row in votes:
                if row["meeting_date"].startswith("2026"):
                    row["nbim_vote"] = "MOT"
            self.assertEqual(ex.console_tables(preds), before)
