"""Refresh commands and HTTP transport use isolated files and mocked HTTP."""

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.error import HTTPError

import run as cli
from src.data import read_records
from src.evidence import http as openrouter


class RefreshTests(unittest.TestCase):
    def test_dashboard_command_launches_the_existing_source_file(self):
        with (
            patch.object(sys, "argv", ["run.py", "dashboard"]),
            patch.object(cli.subprocess, "call", return_value=0) as launch,
        ):
            with self.assertRaises(SystemExit) as stopped:
                cli.main()
        self.assertEqual(stopped.exception.code, 0)
        self.assertTrue(Path(launch.call_args.args[0][-1]).is_file())
        self.assertEqual(Path(launch.call_args.args[0][-1]).name, "dashboard.py")

    def test_openrouter_retries_and_preserves_endpoint_and_payload(self):
        response = Mock()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        response.read.return_value = b'{"answers": {}}'
        error = HTTPError("https://example.test/decisions", 429, "retry", {}, io.BytesIO())
        with (
            patch.object(
                openrouter.urllib.request, "urlopen", side_effect=[error, response]
            ) as send,
            patch.object(openrouter.time, "sleep"),
        ):
            body = {"model": "example", "state": {"board_size": 10}}
            self.assertEqual(
                openrouter.call_model(
                    body, "test-key", url="https://example.test/decisions", timeout=60
                ),
                {"answers": {}},
            )
            request = send.call_args.args[0]
            self.assertEqual(request.full_url, "https://example.test/decisions")
            self.assertEqual(json.loads(request.data), body)
            self.assertEqual(send.call_count, 2)

    def test_cache_keeps_last_record_for_each_identity(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "answers.jsonl"
            path.write_text('{"key":"a","p":0.1}\n{"key":"a","p":0.2}\n')
            self.assertEqual(
                read_records(str(path), lambda r: r["key"]), {"a": {"key": "a", "p": 0.2}}
            )

    def test_refresh_dispatch_preserves_arguments_and_restores_argv(self):
        from src.evidence import judge
        from src.rag import eval as rag_eval

        previous = sys.argv
        with patch.object(judge, "fill") as fill:
            cli.refresh_source("judge", ["--through-year", "2026"])
        self.assertIs(sys.argv, previous)
        fill.assert_called_once_with(2026)

        with patch.object(rag_eval, "run_evaluation") as run_eval:
            cli.refresh_source("rag", ["--workers", "4", "--spend-limit", "2.0"])
        self.assertIs(sys.argv, previous)
        run_eval.assert_called_once_with(stage="all", workers=4, spend_limit=2.0, offline=False)
