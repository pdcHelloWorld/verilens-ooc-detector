from __future__ import annotations

import logging
import re
from typing import Any

import httpx

from app.schemas import RetrievedEvidence

logger = logging.getLogger(__name__)

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")

_GENERIC_STOP = {
    "the", "and", "for", "with", "from", "that", "this", "into", "over", "after", "before",
    "during", "under", "about", "their", "there", "where", "when", "while", "have", "been",
    "were", "will", "would", "could", "should", "says", "said", "left", "right", "center",
    "park", "city", "state", "county", "street", "road", "bridge", "building", "center",
    "house", "hall", "school", "university", "hospital", "airport", "station", "church",
    "news", "photo", "image", "press", "post", "today", "monday", "tuesday", "wednesday",
    "thursday", "friday", "saturday", "sunday", "new", "york", "national", "world", "north",
    "south", "east", "west", "united", "states", "american", "first", "second", "third",
    "president", "former", "candidate", "campaign", "rally", "game", "match", "team",
}


def _extract_meaningful_tokens(text: str) -> set[str]:
    en = {
        w.lower()
        for w in re.findall(r"[A-Za-z0-9]{3,}", text or "")
        if w.lower() not in _GENERIC_STOP
    }
    zh = set(re.findall(r"[\u4e00-\u9fff]{2,}", text or ""))
    return en | zh


def _extract_proper_bigrams(text: str) -> set[str]:
    bigrams: set[str] = set()
    for m in re.finditer(r"\b([A-Z][a-zA-Z]{1,18})\s+([A-Z][a-zA-Z]{1,18})\b", text or ""):
        a, b = m.group(1).lower(), m.group(2).lower()
        if a not in _GENERIC_STOP or b not in _GENERIC_STOP:
            bigrams.add(f"{a} {b}")
    return bigrams


def _compute_web_relevance(query: str, title: str, snippet: str) -> float:
    """
    Strict relevance filter so a single generic word like 'Park' never passes as relevant evidence.
    Requires either an exact proper-noun bigram match OR >= 2 meaningful token overlaps
    (with overlap ratio >= 0.30).
    """
    q_toks = _extract_meaningful_tokens(query)
    if not q_toks:
        return 0.0
    haystack = f"{title} {snippet}".lower()
    h_toks = _extract_meaningful_tokens(haystack)
    overlap = q_toks & h_toks
    q_bigrams = _extract_proper_bigrams(query)
    bigram_hit = any(bg in haystack for bg in q_bigrams)

    if not bigram_hit and len(overlap) < 2:
        return 0.0

    ratio = len(overlap) / max(1, min(len(q_toks), 6))
    if not bigram_hit and ratio < 0.30:
        return 0.0

    score = min(0.85, 0.35 + 0.40 * ratio + (0.15 if bigram_hit else 0.0))
    return round(score, 4)


async def search_live_web_evidence(
    queries: list[str],
    max_results: int = 3,
    round_num: int = 1,
) -> list[RetrievedEvidence]:
    """
    Optional live web evidence supplement (demo toggle only; disabled by default so offline
    NewsCLIPpings benchmark evaluations remain 100% anti-leakage isolated).
    Uses public Wikipedia MediaWiki Search API with strict relevance filtering & source tagging.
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
                    "srlimit": 5,
                    "format": "json",
                }
                resp = await client.get(endpoint, params=params)
                if resp.status_code != 200:
                    continue
                items = (resp.json().get("query") or {}).get("search") or []
                for it in items:
                    title = str(it.get("title") or "").strip()
                    if not title or title.lower() in seen_titles:
                        continue
                    snippet = _HTML_TAG_RE.sub("", str(it.get("snippet") or "")).strip()
                    rel_score = _compute_web_relevance(q, title, snippet)
                    if rel_score <= 0.0:
                        continue
                    seen_titles.add(title.lower())
                    pageid = it.get("pageid")
                    url = f"https://{lang}.wikipedia.org/?curid={pageid}" if pageid else ""
                    evidences.append(
                        RetrievedEvidence(
                            evidence_id=f"WEB_LIVE_{len(evidences) + 1}",
                            title=title,
                            content=f"[Wikipedia 实时联网补充 / {lang.upper()}] {snippet}",
                            publish_date="实时联网",
                            location="Wikipedia",
                            source_outlet=f"实时联网 · Wikipedia ({lang.upper()})",
                            source_url=url,
                            source_type="live_web",
                            similarity_score=rel_score,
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
