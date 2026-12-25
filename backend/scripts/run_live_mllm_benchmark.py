#!/usr/bin/env python3
"""
V2.0 真实 MLLM API 离线对比与消融实验脚本（带断点续跑与本地缓存）
在官方 NewsCLIPpings (Merged/Balanced) 真实图片子集 + 1,230 条防泄漏 VisualNews 知识库上，
使用自定义 OpenAI 兼容 MLLM（如 deepseek-flash）运行全部 5 组方案对比实验并持久化至 MySQL & Markdown 报告。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app.agents.single_model import run_live_newsclippings_benchmark
from app.config import settings
from app.database import SessionLocal, init_db
from app.models import BenchmarkRun
from scripts.run_benchmark import format_markdown_report


async def main() -> None:
    parser = argparse.ArgumentParser(description="Run Live MLLM 5-Scheme Benchmark on Real NewsCLIPpings")
    parser.add_argument("--samples", type=int, default=60, help="Number of balanced NewsCLIPpings test samples (even)")
    parser.add_argument("--threshold", type=float, default=0.24, help="RAG cosine similarity threshold")
    parser.add_argument("--concurrency", type=int, default=6, help="Concurrent sample workers")
    parser.add_argument("--cache-namespace", type=str, default="v4", help="Cache namespace for isolated A/B experiments")
    parser.add_argument("--seed-from", type=str, default=None, help="Optional base namespace to seed unchanged R1 visual/text/single results")
    parser.add_argument("--no-db", action="store_true", help="Skip DB persistence for intermediate A/B checks")
    parser.add_argument("--out-md", type=Path, default=BACKEND_DIR.parent / "docs" / "LIVE_MLLM_BENCHMARK_REPORT.md")
    args = parser.parse_args()

    init_db()
    db = SessionLocal()
    settings.load_persisted_from_db(db)
    print(
        f"Starting LIVE MLLM Benchmark | ns={args.cache_namespace} | seed={args.seed_from} "
        f"| model={settings.runtime.mllm_vision_model} | base={settings.runtime.mllm_api_base} "
        f"| samples={args.samples} | thr={args.threshold}"
    )

    result = await run_live_newsclippings_benchmark(
        max_samples=args.samples,
        threshold=args.threshold,
        concurrency=args.concurrency,
        cache_namespace=args.cache_namespace,
        seed_from_namespace=args.seed_from,
    )

    if not args.no_db:
        row = BenchmarkRun(
            id=result["id"],
            run_name=result["run_name"],
            dataset_name=result["dataset_name"],
            sample_count=result["sample_count"],
            similarity_threshold=result["similarity_threshold"],
            anti_leakage_verified=result["anti_leakage_audit"]["anti_leakage_passed"],
            metrics_json={
                "schemes": result["schemes"],
                "anti_leakage_audit": result["anti_leakage_audit"],
                "positive_count": result["positive_count"],
                "negative_count": result["negative_count"],
                "model_name": result.get("model_name", ""),
                "evaluation_mode": "live_mllm",
            },
            case_studies_json=result["case_studies"],
        )
        db.add(row)
        db.commit()
    db.close()

    md = format_markdown_report(result)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    asyncio.run(main())
