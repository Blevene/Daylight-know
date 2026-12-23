"""Interest-based paper ranking with keyword boosting and LLM scoring.

Scores papers against a user-defined interest profile to select the most
relevant papers from a larger fetch pool. Used between fetching and the
main digest pipeline for any source (arXiv, OpenAlex, etc.).
"""

from __future__ import annotations

import json
import logging
import time

import litellm

from digest_pipeline.config import Settings
from digest_pipeline.fetcher import Paper
from digest_pipeline.llm_utils import parse_llm_json
from digest_pipeline.prompts import load_prompt

logger = logging.getLogger(__name__)

KEYWORD_BOOST = 2
BATCH_SIZE = 20


def compute_keyword_scores(papers: list[Paper], keywords: list[str]) -> list[int]:
    """Score each paper by keyword matches in title and abstract.

    Returns a list of integer scores (one per paper). Each keyword match
    in the title adds KEYWORD_BOOST points, and each match in the
    abstract adds KEYWORD_BOOST points.
    """
    if not keywords:
        return [0] * len(papers)

    lower_keywords = [kw.lower() for kw in keywords]
    scores: list[int] = []
    for paper in papers:
        score = 0
        title_lower = paper.title.lower()
        abstract_lower = paper.abstract.lower()
        for kw in lower_keywords:
            if kw in title_lower:
                score += KEYWORD_BOOST
            if kw in abstract_lower:
                score += KEYWORD_BOOST
        scores.append(score)
    return scores


def _build_ranker_response_format(num_papers: int) -> dict:
    """Build a response_format for ranker scores with integer-typed properties."""
    properties = {f"paper_{i}": {"type": "integer"} for i in range(1, num_papers + 1)}
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "ranker_scores",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": properties,
                "required": list(properties.keys()),
                "additionalProperties": False,
            },
        },
    }


def score_batch_with_llm(
    papers: list[Paper],
    settings: Settings,
    *,
    interest_profile: str = "",
) -> list[int]:
    """Score a batch of papers using the LLM.

    Sends paper titles and abstracts to the configured LLM with the
    interest profile. Returns a list of integer scores (1-10) per paper.
    On failure, returns zeros for graceful degradation.
    """
    if not papers:
        return []

    profile = interest_profile or settings.resolved_interest_profile
    system_prompt = load_prompt("ranker").replace("{interest_profile}", profile)

    # Build user message with paper titles and abstracts
    parts: list[str] = []
    for i, p in enumerate(papers, 1):
        parts.append(f"paper_{i}: {p.title}\n{p.abstract[:500]}")
    user_prompt = "\n---\n".join(parts)

    response_format = _build_ranker_response_format(len(papers))
    max_attempts = 5
    for attempt in range(1, max_attempts + 1):
        try:
            response = litellm.completion(
                model=settings.llm_model,
                max_tokens=512,
                api_key=settings.llm_api_key,
                api_base=settings.llm_api_base,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                response_format=response_format,
            )
            raw = response.choices[0].message.content or ""
            parsed = parse_llm_json(raw)
            return [
                max(0, min(10, int(parsed.get(f"paper_{i}", 0)))) for i in range(1, len(papers) + 1)
            ]
        except (json.JSONDecodeError, ValueError, KeyError) as exc:
            logger.warning(
                "LLM scoring parse error (attempt %d/%d): %s",
                attempt,
                max_attempts,
                exc,
            )
            if attempt < max_attempts:
                time.sleep(2**attempt)
                continue
            logger.warning(
                "LLM scoring failed after %d attempts — falling back to zero scores.", max_attempts
            )
            return [0] * len(papers)
        except litellm.RateLimitError as exc:
            logger.warning(
                "Rate-limited during scoring (attempt %d/%d): %s",
                attempt,
                max_attempts,
                exc,
            )
            if attempt < max_attempts:
                time.sleep(2**attempt)
                continue
            logger.warning(
                "LLM scoring rate-limited after %d attempts — falling back to zero scores.",
                max_attempts,
            )
            return [0] * len(papers)
        except Exception:
            logger.warning("LLM scoring failed — falling back to zero scores.", exc_info=True)
            return [0] * len(papers)

    return [0] * len(papers)


def rank_papers(
    papers: list[Paper],
    settings: Settings,
    *,
    interest_profile: str = "",
    interest_keywords: list[str] | None = None,
    max_results: int = 20,
) -> list[Paper]:
    """Rank papers by relevance and return the top N.

    Combines keyword boost scores with LLM-based relevance scoring.
    Uses explicit parameters if provided, otherwise falls back to
    pipeline-wide settings. If no interest profile or keywords are
    configured, returns papers unchanged.
    """
    profile = interest_profile or settings.resolved_interest_profile
    keywords = interest_keywords if interest_keywords is not None else settings.interest_keywords

    if not profile and not keywords:
        return papers

    if len(papers) <= max_results:
        return papers

    # 1. Keyword scores
    keyword_scores = compute_keyword_scores(papers, keywords)

    # 2. LLM scores (in batches)
    llm_scores = [0] * len(papers)
    if profile:
        for start in range(0, len(papers), BATCH_SIZE):
            batch = papers[start : start + BATCH_SIZE]
            batch_scores = score_batch_with_llm(batch, settings, interest_profile=profile)
            for j, score in enumerate(batch_scores):
                llm_scores[start + j] = score

    # 3. Combine and sort
    combined = [
        (kw + llm, i, paper)
        for i, (paper, kw, llm) in enumerate(zip(papers, keyword_scores, llm_scores))
    ]
    combined.sort(key=lambda x: (-x[0], x[1]))  # highest score first, stable order

    ranked = [paper for _, _, paper in combined[:max_results]]
    logger.info(
        "Ranked %d papers -> top %d (score range: %d-%d).",
        len(papers),
        len(ranked),
        combined[-1][0],
        combined[0][0],
    )
    return ranked
