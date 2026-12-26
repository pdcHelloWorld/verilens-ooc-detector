#!/usr/bin/env python3
"""
离线对比与消融实验评测脚本 (对应开题报告第 2.3 节与第 5 章)
自动运行 5 组方案对比（本文完整多智能体、去补检反馈、去分步拆解、去RAG、单模型直判），
输出论文可用 Markdown 表格与 JSON 实验报告。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app.agents.single_model import run_full_benchmark
from app.database import init_db


def format_markdown_report(result: dict) -> str:
    audit = result["anti_leakage_audit"]
    lines = [
        f"# {result['run_name']}",
        "",
        f"- **评测数据集**: `{result['dataset_name']}`",
        f"- **样本统计**: 共 {result['sample_count']} 条（正样本 OOC={result['positive_count']}，负样本 Pristine={result['negative_count']}，1:1 均衡）",
        f"- **RAG 相似度阈值**: `{result['similarity_threshold']}` (Top-{audit['top_k']})",
        f"- **防同源泄漏校验**: `{'PASS (0重叠)' if audit['anti_leakage_passed'] else 'FAIL'}` "
        f"(文章ID交集={audit['article_id_overlap_count']}，图像ID交集={audit['image_id_overlap_count']})",
        "",
        "## 一、主实验与消融实验指标对比表（二分类主标签口径）",
        "",
        "| 方案名称 | 架构配置 | Accuracy (%) | Precision (%) | Recall (%) | Macro-F1 (%) | Hit@5 (%) | 证据不足占比 (%) | 可解释证据链 |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in result["schemes"]:
        lines.append(
            f"| {s['name']} | {s['tag']} | **{s['accuracy']:.2f}** | {s['precision']:.2f} | "
            f"{s['recall']:.2f} | **{s['macro_f1']:.2f}** | {s['hit_at_5']:.2f} | "
            f"{s['insufficient_ratio']:.2f} | {'支持' if s['explainable'] else '无'} |"
        )

    lines.extend(["", "## 二、典型案例证据链定性对比", ""])
    for cs in result["case_studies"]:
        lines.extend(
            [
                f"### 案例 `{cs['sample_id']}` ({cs['ooc_type']})",
                f"- **待检配文**: {cs['caption']}",
                f"- **真实标签**: {cs['ground_truth']}",
                f"- **单模型直判**: {cs['single_model']['prediction']} ({'正确' if cs['single_model']['correct'] else '误判'}) — {cs['single_model']['explanation']}",
                f"- **去补检消融**: {cs['ablation_no_feedback']['prediction']} ({'正确' if cs['ablation_no_feedback']['correct'] else '误判'}) — {cs['ablation_no_feedback']['explanation']}",
                f"- **本文多智能体**: {cs['multi_agent_full']['prediction']} ({'正确' if cs['multi_agent_full']['correct'] else '误判'}) "
                f"| 补检触发={cs['multi_agent_full']['re_retrieval_triggered']} | 引用证据={cs['multi_agent_full']['cited_evidences']}",
                f"  - 结论摘要：{cs['multi_agent_full']['explanation']}",
                "",
            ]
        )
    return "\n".join(lines)


async def main() -> None:
    parser = argparse.ArgumentParser(description="Run Multi-Agent vs Single-Model & Ablation Benchmark")
    parser.add_argument("--threshold", type=float, default=0.24, help="RAG cosine similarity threshold")
    parser.add_argument(
        "--out-json",
        type=Path,
        default=BACKEND_DIR / "data" / "benchmark_latest.json",
    )
    parser.add_argument(
        "--out-md",
        type=Path,
        default=BACKEND_DIR.parent / "docs" / "BENCHMARK_REPORT.md",
    )
    args = parser.parse_args()

    init_db()
    result = await run_full_benchmark(threshold=args.threshold)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    md_text = format_markdown_report(result)
    args.out_md.write_text(md_text, encoding="utf-8")
    print(md_text)


if __name__ == "__main__":
    asyncio.run(main())
