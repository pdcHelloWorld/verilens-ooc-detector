from __future__ import annotations

import logging
import re
from typing import Any

import httpx

from app.schemas import RetrievedEvidence

logger = logging.getLogger(__name__)

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


async def search_live_web_evidence(
    queries: list[str],
    max_results: int = 3,
    round_num: int = 1,
) -> list[RetrievedEvidence]:
    """
    Optional live web evidence supplement (demo toggle only; disabled by default so offline
    NewsCLIPpings benchmark evaluations remain 100% anti-leakage isolated).
    Uses public Wikipedia MediaWiki Search API with strict timeout & graceful degradation.
    """
    clean_queries = [q.strip() for q in queries if q and q.strip()][:2]
    if not clean_queries:
        return []

    evidences: list[RetrievedEvidence] = []
    seen_titles: set[str] = set()
    headers = {"User-Agent": "VeriLens/5.0 (https://github.com/pdcHelloWorld/verilens-ooc-detector)"}

    try:
        async with httpx.AsyncClient(timeout=6.0, headers=headers, follow_redirects=True) as client:
            for q in clean_queries:
                lang = "zh" if _CJK_RE.search(q) else "en"
                endpoint = f"https://{lang}.wikipedia.org/w/api.php"
                params: dict[str, Any] = {
                    "action": "query",
                    "list": "search",
                    "srsearch": q[:180],
                    "srlimit": max_results,
                    "format": "json",
                }
                resp = await client.get(endpoint, params=params)
                if resp.status_code != 200:
                    continue
                items = (resp.json().get("query") or {}).get("search") or []
                for idx, it in enumerate(items):
                    title = str(it.get("title") or "").strip()
                    if not title or title.lower() in seen_titles:
                        continue
                    seen_titles.add(title.lower())
                    snippet = _HTML_TAG_RE.sub("", str(it.get("snippet") or "")).strip()
                    pageid = it.get("pageid")
                    url = f"https://{lang}.wikipedia.org/?curid={pageid}" if pageid else ""
                    evidences.append(
                        RetrievedEvidence(
                            evidence_id=f"WEB_LIVE_{len(evidences) + 1}",
                            title=f"[实时联网] {title}",
                            content=f"[WIKIPEDIA LIVE / {lang.upper()}] {snippet}",
                            publish_date="Live Web",
                            location="Online",
                            source_outlet=f"LIVE WEB ({lang.upper()}.WIKI)",
                            source_url=url,
                            similarity_score=round(max(0.45, 0.62 - idx * 0.05), 4),
                            passed_threshold=True,
                            round_found=round_num,
                            matched_query=q,
                        )
                    )
                    if len(evidences) >= max_results:
                        return evidences
    except Exception as exc:
        logger.warning("Live web evidence search degraded gracefully: %s", exc)

    return evidences
