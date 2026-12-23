"""Subprocess isolation launcher and CLI worker for paper ingestion.

Keeping this module free of top-level ``chromadb``, ``onnxruntime``,
``chonkie``, and ``model2vec`` imports guarantees that when
``settings.pipeline_ingest_subprocess`` is enabled, the parent digest process
never loads ChromaDB's HNSW index or ONNX Runtime into memory.  Once the child
process exits, the OS reclaims the entire ingestion memory footprint before
ranking, summarization, and email generation run.
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import tempfile
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from digest_pipeline.config import Settings
from digest_pipeline.fetcher import Paper

logger = logging.getLogger(__name__)

EXIT_CHROMA_ERROR = 2
_REDACTED_SETTING_KEYS = ("llm_api_key", "smtp_password", "huggingface_token", "openalex_api_key")


def _serialize_paper(paper: Paper) -> dict[str, Any]:
    """Serialize a ``Paper`` dataclass to a JSON-compatible dict."""
    return {
        "paper_id": paper.paper_id,
        "title": paper.title,
        "authors": list(paper.authors),
        "abstract": paper.abstract,
        "url": paper.url,
        "published": paper.published.isoformat(),
        "source": paper.source,
        "pdf_path": str(paper.pdf_path) if paper.pdf_path is not None else None,
        "categories": list(paper.categories),
        "upvotes": paper.upvotes,
        "fields_of_study": list(paper.fields_of_study),
    }


def _deserialize_paper(data: dict[str, Any]) -> Paper:
    """Reconstruct a ``Paper`` dataclass from its serialized dict."""
    pdf_path = data.get("pdf_path")
    return Paper(
        paper_id=data["paper_id"],
        title=data["title"],
        authors=list(data.get("authors") or []),
        abstract=data.get("abstract", ""),
        url=data["url"],
        published=datetime.fromisoformat(data["published"]),
        source=data.get("source", "arxiv"),
        pdf_path=Path(pdf_path) if pdf_path is not None else None,
        categories=list(data.get("categories") or []),
        upvotes=int(data.get("upvotes", 0)),
        fields_of_study=list(data.get("fields_of_study") or []),
    )


def ingest_papers_subprocess(papers: list[Paper], settings: Settings) -> list[Paper]:
    """Run ingestion in a short-lived child process and map processed IDs back."""
    if not papers:
        return []

    paper_by_id: dict[str, Paper] = {}
    for paper in papers:
        paper_by_id.setdefault(paper.paper_id, paper)

    with tempfile.TemporaryDirectory(prefix="digest_ingest_") as tmpdir:
        tmp = Path(tmpdir)
        in_path = tmp / "input.json"
        out_path = tmp / "output.json"

        settings_dict = settings.model_dump(mode="json")
        for secret_key in _REDACTED_SETTING_KEYS:
            if secret_key in settings_dict:
                settings_dict[secret_key] = ""

        payload = {
            "settings": settings_dict,
            "papers": [_serialize_paper(p) for p in papers],
        }
        in_path.write_text(json.dumps(payload), encoding="utf-8")

        cmd = [
            sys.executable,
            "-m",
            "digest_pipeline.ingest_worker",
            "--input",
            str(in_path),
            "--output",
            str(out_path),
        ]
        if logging.getLogger().isEnabledFor(logging.DEBUG):
            cmd.append("--verbose")

        proc = subprocess.run(cmd, check=False)

        if proc.returncode == EXIT_CHROMA_ERROR:
            logger.critical("ChromaDB connection failed in ingestion worker — halting pipeline.")
            sys.exit(1)
        if proc.returncode != 0:
            logger.critical(
                "Ingestion worker exited with code %d — halting pipeline.",
                proc.returncode,
            )
            sys.exit(1)

        if not out_path.exists():
            logger.critical("Ingestion worker produced no output manifest — halting pipeline.")
            sys.exit(1)

        output = json.loads(out_path.read_text(encoding="utf-8"))
        processed_ids: list[str] = output.get("processed_paper_ids", [])

    return [paper_by_id[pid] for pid in processed_ids if pid in paper_by_id]


def ingest_papers(papers: list[Paper], settings: Settings) -> list[Paper]:
    """Ingest *papers* using subprocess isolation (default) or in-process fallback."""
    if not papers:
        return []

    if settings.pipeline_ingest_subprocess:
        return ingest_papers_subprocess(papers, settings)

    from digest_pipeline.ingest import ingest_papers_in_process
    from digest_pipeline.vectorstore import VectorStoreError

    try:
        result = ingest_papers_in_process(papers, settings)
    except VectorStoreError:
        logger.critical("ChromaDB connection failed — halting pipeline.")
        sys.exit(1)
    return result.processed_papers


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint executed inside the isolated ingestion subprocess."""
    parser = argparse.ArgumentParser(description="Isolated Daylight ingestion worker")
    parser.add_argument("--input", required=True, help="Path to input JSON manifest")
    parser.add_argument("--output", required=True, help="Path to output JSON manifest")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable DEBUG logging")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    in_path = Path(args.input)
    out_path = Path(args.output)
    payload = json.loads(in_path.read_text(encoding="utf-8"))
    settings = Settings.model_validate(payload["settings"])
    papers = [_deserialize_paper(p) for p in payload["papers"]]

    from digest_pipeline.ingest import ingest_papers_in_process
    from digest_pipeline.vectorstore import VectorStoreError

    try:
        result = ingest_papers_in_process(papers, settings)
    except VectorStoreError:
        logger.critical("ChromaDB connection failed in ingestion worker.")
        return EXIT_CHROMA_ERROR

    output = {
        "processed_paper_ids": [p.paper_id for p in result.processed_papers],
        "stats": asdict(result.stats),
    }
    out_path.write_text(json.dumps(output), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
