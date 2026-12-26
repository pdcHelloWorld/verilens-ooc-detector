from __future__ import annotations

import io
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.platypus import Image as RLImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

_FONT_REGISTERED = False


def _ensure_cjk_font() -> str:
    global _FONT_REGISTERED
    if not _FONT_REGISTERED:
        pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
        _FONT_REGISTERED = True
    return "STSong-Light"


def _p(text: Any, style: ParagraphStyle) -> Paragraph:
    raw = str(text if text is not None else "").strip() or "-"
    return Paragraph(escape(raw).replace("\n", "<br/>"), style)


def generate_detection_pdf(record: dict[str, Any], image_path: Path | None = None) -> bytes:
    """Render a structured A4 Chinese/English PDF verification report for a single detection record."""
    font_name = _ensure_cjk_font()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=f"VeriLens 核查报告 - {record.get('record_id', '')[:8]}",
    )

    base = getSampleStyleSheet()
    title_st = ParagraphStyle(
        "VLTitle",
        parent=base["Title"],
        fontName=font_name,
        fontSize=16,
        leading=22,
        textColor=colors.HexColor("#0f172a"),
        spaceAfter=4,
    )
    sub_st = ParagraphStyle(
        "VLSub",
        parent=base["Normal"],
        fontName=font_name,
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#475569"),
        spaceAfter=10,
    )
    h2_st = ParagraphStyle(
        "VLH2",
        parent=base["Heading2"],
        fontName=font_name,
        fontSize=11.5,
        leading=16,
        textColor=colors.HexColor("#1d4ed8"),
        spaceBefore=10,
        spaceAfter=5,
    )
    body_st = ParagraphStyle(
        "VLBody",
        parent=base["Normal"],
        fontName=font_name,
        fontSize=9.5,
        leading=14.5,
        textColor=colors.HexColor("#1e293b"),
    )
    small_st = ParagraphStyle(
        "VLSmall",
        parent=base["Normal"],
        fontName=font_name,
        fontSize=8.5,
        leading=12.5,
        textColor=colors.HexColor("#334155"),
    )

    arb = record.get("arbitration_output") or {}
    vis = record.get("visual_output") or {}
    txt = record.get("text_output") or {}
    ret = record.get("retrieval_output") or {}

    status = str(record.get("display_status", "INSUFFICIENT_EVIDENCE"))
    status_zh_map = {
        "INCONSISTENT": "脱离语境失实 (INCONSISTENT)",
        "CONSISTENT": "图文一致 (CONSISTENT)",
        "INSUFFICIENT_EVIDENCE": "证据不足待核 (INSUFFICIENT_EVIDENCE)",
    }
    status_color = (
        colors.HexColor("#b91c1c")
        if status == "INCONSISTENT"
        else colors.HexColor("#15803d")
        if status == "CONSISTENT"
        else colors.HexColor("#b45309")
    )

    story: list[Any] = [
        _p("VeriLens 多智能体图文失实信息核查报告", title_st),
        _p(
            f"记录编号：{record.get('record_id', '-')}  |  生成时间：{record.get('created_at', '-')[:19]}  |  "
            f"引擎：{record.get('llm_provider', '-')}  |  总耗时：{record.get('latency_ms', 0)} ms",
            sub_st,
        ),
    ]

    # 1. Verdict Summary Card
    conf_pct = f"{round(float(record.get('confidence', 0.0)) * 100)}%"
    verdict_rows = [
        [
            _p("最终裁决结论", body_st),
            _p(
                f"{status_zh_map.get(status, status)}（Binary={record.get('binary_label', 0)}，综合置信度 {conf_pct}）",
                ParagraphStyle("VLVerdict", parent=body_st, textColor=status_color),
            ),
        ],
        [
            _p("检索与反馈状态", body_st),
            _p(
                f"检索轮次：{record.get('retrieval_rounds', 1)} 轮  |  "
                f"单轮补检触发：{'是' if record.get('re_retrieval_triggered') else '否'}  |  "
                f"有效证据：{len(ret.get('final_evidences') or [])} 条",
                body_st,
            ),
        ],
        [
            _p("仲裁综述", body_st),
            _p(arb.get("verdict_summary") or record.get("evidence_summary") or "-", body_st),
        ],
    ]
    vt = Table(verdict_rows, colWidths=[32 * mm, 142 * mm])
    vt.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f1f5f9")),
                ("BACKGROUND", (1, 0), (1, -1), colors.HexColor("#ffffff")),
                ("BOX", (0, 0), (-1, -1), 0.7, colors.HexColor("#cbd5e1")),
                ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#e2e8f0")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(vt)
    story.append(Spacer(1, 6))

    # 2. Input Image + Caption
    story.append(_p("一、待核验图文输入", h2_st))
    img_cell: Any = _p("（图片文件未嵌入）", small_st)
    if image_path and image_path.exists():
        try:
            rl_img = RLImage(str(image_path))
            max_w, max_h = 56 * mm, 42 * mm
            iw, ih = float(rl_img.imageWidth or 1), float(rl_img.imageHeight or 1)
            scale = min(max_w / iw, max_h / ih, 1.0)
            rl_img.drawWidth = iw * scale
            rl_img.drawHeight = ih * scale
            img_cell = rl_img
        except Exception:
            img_cell = _p("（图片预览加载失败）", small_st)

    cap_block = [
        [
            img_cell,
            _p(
                f"配文内容：\n{record.get('caption', '-')}\n\n"
                f"图片路径：{record.get('image_url', '-')}",
                body_st,
            ),
        ]
    ]
    ct = Table(cap_block, colWidths=[60 * mm, 114 * mm])
    ct.setStyle(
        TableStyle(
            [
                ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#cbd5e1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ALIGN", (0, 0), (0, 0), "CENTER"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(ct)

    # 3. Three-Dimension Consistency Matrix
    dims = arb.get("dimensions") or []
    if dims:
        story.append(_p("二、三维度交叉核验矩阵", h2_st))
        dim_map = {"MATCH": "一致", "CONFLICT": "存在冲突", "UNCERTAIN": "待确认"}
        d_rows = [[_p("核验维度", small_st), _p("状态", small_st), _p("核验分析与证据引用", small_st)]]
        for d in dims:
            cites = ", ".join(f"[{c}]" for c in (d.get("cited_evidence_ids") or []))
            exp = d.get("explanation", "-")
            if cites:
                exp = f"{exp}  引用：{cites}"
            d_rows.append(
                [
                    _p(d.get("label") or d.get("dimension", "-"), small_st),
                    _p(dim_map.get(str(d.get("status", "")).upper(), d.get("status", "-")), small_st),
                    _p(exp, small_st),
                ]
            )
        dt = Table(d_rows, colWidths=[30 * mm, 24 * mm, 120 * mm])
        dt.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e2e8f0")),
                    ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#cbd5e1")),
                    ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#e2e8f0")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(dt)

    # 4. Visual & Text Structured Observations
    story.append(_p("三、多智能体模态拆解摘要", h2_st))
    obs_rows = [
        [_p("视觉理解 Agent", small_st), _p(f"画面描述：{vis.get('summary', '-')}\n场景：{vis.get('scene', '-')} | OCR：{', '.join(vis.get('ocr_text') or []) or '无'}", small_st)],
        [_p("文本抽取 Agent", small_st), _p(f"声称时间：{txt.get('claimed_time', '-')} | 声称地点：{txt.get('claimed_location', '-')}\n核心断言：{txt.get('core_claim', '-')}\n检索 Query：{' ; '.join(txt.get('retrieval_queries') or []) or '无'}", small_st)],
    ]
    ot = Table(obs_rows, colWidths=[32 * mm, 142 * mm])
    ot.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f8fafc")),
                ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#cbd5e1")),
                ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#e2e8f0")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(ot)

    # 5. Reasoning Steps
    steps = arb.get("reasoning_steps") or []
    if steps:
        story.append(_p("四、可解释推理链路", h2_st))
        for st in steps:
            cites = " ".join(f"[{c}]" for c in (st.get("cited_evidence_ids") or []))
            line = f"{st.get('step_index', '-')}. {st.get('title', '')}：{st.get('detail', '')}"
            if cites:
                line += f"  ({cites})"
            story.append(_p(line, small_st))
            story.append(Spacer(1, 2))

    # 6. Referenced External Evidences
    evs = ret.get("final_evidences") or []
    if evs:
        story.append(_p("五、外部参考证据档案", h2_st))
        e_rows = [[_p("证据编号", small_st), _p("来源 / 轮次", small_st), _p("相似度", small_st), _p("证据内容摘要", small_st)]]
        for ev in evs[:8]:
            src = f"{ev.get('source_outlet', '-')} / R{ev.get('round_found', 1)}"
            sim = f"{float(ev.get('similarity_score', 0.0)):.3f}"
            snippet = f"{ev.get('title', '')}\n{str(ev.get('content', ''))[:200]}"
            if ev.get("source_url"):
                snippet += f"\nURL: {ev['source_url']}"
            e_rows.append([_p(ev.get("evidence_id", "-"), small_st), _p(src, small_st), _p(sim, small_st), _p(snippet, small_st)])
        et = Table(e_rows, colWidths=[26 * mm, 28 * mm, 16 * mm, 104 * mm])
        et.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e2e8f0")),
                    ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#cbd5e1")),
                    ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#e2e8f0")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 4),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(et)

    doc.build(story)
    return buf.getvalue()
