#!/usr/bin/env python3
"""
防同源泄漏 RAG 知识库构建与 ID 交叉校验脚本 (对应开题报告第 2.2 节与第 3.2 节)

支持两种模式：
1. 默认模式：校验并同步内置 `data/knowledge_base.json` 与 `data/eval_dataset.json`，
   严格验证 article_id 与 image_id 交集为空（零泄漏）。
2. 完整 VisualNews + NewsCLIPpings 导入模式：
   python scripts/build_anti_leakage_kb.py \
       --visualnews /path/to/visualnews_data.json \
       --newsclippings-val /path/to/val.json \
       --newsclippings-test /path/to/test.json \
       --output data/visualnews_train_kb.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app.config import DATA_DIR
from app.rag.knowledge_base import kb_service


def load_json_records(path: Path) -> list[dict]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict):
        for key in ("annotations", "data", "items", "articles"):
            if isinstance(raw.get(key), list):
                return raw[key]
    raise ValueError(f"Unsupported JSON structure in {path}")


def filter_visualnews_anti_leakage(
    visualnews_path: Path,
    val_path: Path | None,
    test_path: Path | None,
    output_path: Path,
    max_articles: int = 50000,
) -> dict:
    excluded_article_ids: set[str] = set()
    excluded_image_ids: set[str] = set()

    for split_p in (val_path, test_path):
        if split_p and split_p.exists():
            for rec in load_json_records(split_p):
                for key in ("id", "article_id", "caption_id"):
                    if rec.get(key) is not None:
                        excluded_article_ids.add(str(rec[key]))
                for key in ("image_id", "img_id"):
                    if rec.get(key) is not None:
                        excluded_image_ids.add(str(rec[key]))

    vn_records = load_json_records(visualnews_path)
    kept: list[dict] = []
    dropped_leakage = 0

    for idx, rec in enumerate(vn_records):
        art_id = str(rec.get("id") or rec.get("article_id") or f"VN_{idx}")
        img_id = str(rec.get("image_id") or rec.get("img_id") or "")
        if art_id in excluded_article_ids or (img_id and img_id in excluded_image_ids):
            dropped_leakage += 1
            continue
        kept.append(
            {
                "id": art_id,
                "source_dataset": "VisualNews_Train",
                "source_image_id": img_id,
                "data_split": "train",
                "title": str(rec.get("caption") or rec.get("title") or "")[:500],
                "content": str(rec.get("article") or rec.get("caption") or "")[:2000],
                "publish_date": str(rec.get("date") or rec.get("publish_date") or "")[:32],
                "location": str(rec.get("location") or "")[:128],
                "entities": rec.get("entities") or [],
                "scene_tags": rec.get("scene_tags") or [],
                "source_outlet": str(rec.get("source") or "VisualNews")[:128],
                "source_url": str(rec.get("url") or "")[:500],
            }
        )
        if len(kept) >= max_articles:
            break

    # Final strict anti-leakage assertion
    kept_art_ids = {x["id"] for x in kept}
    kept_img_ids = {x["source_image_id"] for x in kept if x["source_image_id"]}
    assert len(kept_art_ids & excluded_article_ids) == 0, "Article ID leakage detected!"
    assert len(kept_img_ids & excluded_image_ids) == 0, "Image ID leakage detected!"

    output_path.write_text(json.dumps(kept, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "total_visualnews_scanned": len(vn_records),
        "dropped_for_anti_leakage": dropped_leakage,
        "kept_train_articles": len(kept),
        "output_path": str(output_path),
        "anti_leakage_verified": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & verify anti-leakage VisualNews RAG knowledge base")
    parser.add_argument("--visualnews", type=Path, default=None, help="Path to VisualNews JSON file")
    parser.add_argument("--newsclippings-val", type=Path, default=None, help="Path to NewsCLIPpings val.json")
    parser.add_argument("--newsclippings-test", type=Path, default=None, help="Path to NewsCLIPpings test.json")
    parser.add_argument("--output", type=Path, default=DATA_DIR / "visualnews_train_kb.json")
    parser.add_argument("--max-articles", type=int, default=50000)
    args = parser.parse_args()

    if args.visualnews:
        report = filter_visualnews_anti_leakage(
            visualnews_path=args.visualnews,
            val_path=args.newsclippings_val,
            test_path=args.newsclippings_test,
            output_path=args.output,
            max_articles=args.max_articles,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        kb_service.initialize()
        audit = kb_service.audit_anti_leakage()
        print("=== 内置防同源泄漏知识库核查报告 ===")
        print(json.dumps(audit, ensure_ascii=False, indent=2))
        if not audit["anti_leakage_passed"]:
            sys.exit(1)


if __name__ == "__main__":
    main()
