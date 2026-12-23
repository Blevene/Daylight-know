"""End-to-end pipeline tests.

Test IDs: PL-1, PL-2, PL-3, PL-4, PL-5, PL-6
"""

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from digest_pipeline import emailer as emailer_mod
from digest_pipeline.ingestion_ledger import IngestionLedger
from digest_pipeline.pipeline import run


@pytest.mark.e2e
@pytest.mark.timeout(120)
class TestPipelineE2E:
    """Full pipeline tests with real local deps and stubbed LLM."""

    def test_full_dry_run(self, e2e_settings, make_paper, sample_pdf, capsys):
        """PL-1: Full E2E dry-run: fixture PDF -> chunk -> ChromaDB -> LLM stub -> console."""
        paper = make_paper(pdf_path=sample_pdf)

        with patch("digest_pipeline.pipeline.fetch_papers", return_value=[paper]):
            run(e2e_settings)

        captured = capsys.readouterr()
        # Per-paper output: paper title and stub summary
        assert "Test Paper" in captured.out
        assert "E2E stub summary" in captured.out

    def test_mixed_parseable_unparseable(
        self, e2e_settings, make_paper, sample_pdf, corrupt_file, capsys
    ):
        """PL-2: One valid PDF + one corrupt -> only valid one in summary."""
        valid_paper = make_paper(pdf_path=sample_pdf, paper_id="valid.001")
        corrupt_paper = make_paper(pdf_path=corrupt_file, paper_id="corrupt.001")

        with patch(
            "digest_pipeline.pipeline.fetch_papers", return_value=[valid_paper, corrupt_paper]
        ):
            run(e2e_settings)

        captured = capsys.readouterr()
        assert "E2E stub summary" in captured.out

    def test_vectorstore_error_exits_with_code_1(self, e2e_settings, make_paper, sample_pdf):
        """PL-3: VectorStoreError mid-pipeline -> sys.exit(1)."""
        paper = make_paper(pdf_path=sample_pdf)

        # Make ChromaDB unreachable by pointing to an invalid path
        e2e_settings.chroma_persist_dir = Path("/proc/nonexistent/impossible")

        with patch("digest_pipeline.pipeline.fetch_papers", return_value=[paper]):
            with pytest.raises(SystemExit) as exc_info:
                run(e2e_settings)
            assert exc_info.value.code == 1

    def test_cli_args(self, e2e_settings, make_paper, sample_pdf, capsys, monkeypatch):
        """PL-4: CLI main() with --dry-run --topics cs.CL -v."""
        from digest_pipeline.pipeline import main

        paper = make_paper(pdf_path=sample_pdf)

        monkeypatch.setattr(
            "sys.argv",
            ["digest-pipeline", "--dry-run", "--topics", "cs.CL", "-v"],
        )

        with (
            patch("digest_pipeline.pipeline.get_settings", return_value=e2e_settings),
            patch("digest_pipeline.pipeline.fetch_papers", return_value=[paper]),
        ):
            main()

        captured = capsys.readouterr()
        assert "E2E stub summary" in captured.out

    def test_all_unparseable_early_exit(self, e2e_settings, make_paper, corrupt_file):
        """PL-6: All papers unparseable -> pipeline returns without calling summarize."""
        paper = make_paper(pdf_path=corrupt_file)

        with (
            patch("digest_pipeline.pipeline.fetch_papers", return_value=[paper]),
            patch("digest_pipeline.pipeline.summarize") as mock_summarize,
        ):
            run(e2e_settings)
            mock_summarize.assert_not_called()

    def test_two_day_run_skips_reembedding_unselected_paper_and_preserves_email_format(
        self, e2e_settings, make_paper, sample_pdf, tmp_path
    ):
        """Day 1 ingests 2 papers and emails 1; Day 2 reuses the unselected paper without re-ingesting."""
        p_selected = make_paper(
            pdf_path=sample_pdf,
            paper_id="2603.80001",
            title="Selected Paper",
            categories=["cs.AI"],
        )
        p_unselected = make_paper(
            pdf_path=sample_pdf,
            paper_id="2603.80002",
            title="Unselected Paper",
            categories=["cs.LG"],
        )

        built_messages = []
        real_build_email = emailer_mod._build_email

        def _capture_email(*args, **kwargs):
            msg = real_build_email(*args, **kwargs)
            built_messages.append(msg)
            return msg

        # Day 1: fetch both, rank selects only p_selected
        with (
            patch("digest_pipeline.pipeline.fetch_papers", return_value=[p_selected, p_unselected]),
            patch("digest_pipeline.pipeline.rank_papers", return_value=[p_selected]),
            patch("digest_pipeline.emailer._build_email", side_effect=_capture_email),
        ):
            run(e2e_settings)

        assert len(built_messages) == 1
        day1_parts = {
            p.get_content_subtype(): p.get_payload(decode=True).decode("utf-8")
            for p in built_messages[0].get_payload()
        }
        assert "Selected Paper" in day1_parts["plain"]
        assert "Unselected Paper" not in day1_parts["plain"]
        assert "<h3>Summary</h3>" in day1_parts["html"]
        assert "<h3>ELI5</h3>" in day1_parts["html"]
        assert "<h3>Practical Implications</h3>" in day1_parts["html"]
        assert "<h3>Critique</h3>" in day1_parts["html"]
        assert "E2E stub summary." in day1_parts["html"]

        with IngestionLedger(e2e_settings.ingestion_ledger_path) as ledger:
            rec1 = ledger.get("2603.80001")
            rec2 = ledger.get("2603.80002")
            assert rec1 is not None and rec1.status == "stored"
            assert rec2 is not None and rec2.status == "stored"
            day1_unselected_updated_at = rec2.updated_at

        # Day 2: fetch both again; p_selected is filtered by seen_papers.json,
        # p_unselected hits ingestion_ledger.db (no re-ingest) and enters Day 2 digest.
        with (
            patch("digest_pipeline.pipeline.fetch_papers", return_value=[p_selected, p_unselected]),
            patch("digest_pipeline.pipeline.rank_papers", return_value=[p_unselected]),
            patch("digest_pipeline.emailer._build_email", side_effect=_capture_email),
        ):
            run(e2e_settings)

        assert len(built_messages) == 2
        day2_parts = {
            p.get_content_subtype(): p.get_payload(decode=True).decode("utf-8")
            for p in built_messages[1].get_payload()
        }
        assert "Unselected Paper" in day2_parts["plain"]
        assert "Selected Paper" not in day2_parts["plain"]
        assert "<h3>Summary</h3>" in day2_parts["html"]
        assert "<h3>ELI5</h3>" in day2_parts["html"]
        assert "E2E stub summary." in day2_parts["html"]

        with IngestionLedger(e2e_settings.ingestion_ledger_path) as ledger:
            rec2_day2 = ledger.get("2603.80002")
            assert rec2_day2 is not None
            assert rec2_day2.updated_at == day1_unselected_updated_at

    def test_subprocess_parent_never_imports_chromadb_or_onnxruntime(
        self, e2e_settings, sample_pdf, tmp_path
    ):
        """Fresh parent process running pipeline.run() must never load chromadb or onnxruntime."""
        seen_path = tmp_path / "isolated_seen.json"
        script = f"""
import sys
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from digest_pipeline import pipeline, seen_papers
from digest_pipeline.config import Settings
from digest_pipeline.fetcher import Paper

seen_path = Path({str(seen_path)!r})
pipeline.load_seen = lambda path=seen_path: seen_papers.load_seen(path)
pipeline.save_seen = lambda seen, path=seen_path, **kw: seen_papers.save_seen(seen, path, **kw)

settings = Settings.model_validate({e2e_settings.model_dump(mode="json")!r})
paper = Paper(
    paper_id="2603.80099",
    title="Isolation Paper",
    authors=["Alice"],
    abstract="Abstract.",
    url="https://arxiv.org/abs/2603.80099",
    published=datetime(2026, 3, 1, tzinfo=timezone.utc),
    pdf_path=Path({str(sample_pdf)!r}),
)
with patch("digest_pipeline.pipeline.fetch_papers", return_value=[paper]):
    pipeline.run(settings)

assert "chromadb" not in sys.modules, "Parent process imported chromadb!"
assert "onnxruntime" not in sys.modules, "Parent process imported onnxruntime!"
print("PARENT_ISOLATION_OK")
"""
        env = dict(os.environ)
        env["ANONYMIZED_TELEMETRY"] = "False"
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
        assert "PARENT_ISOLATION_OK" in proc.stdout
