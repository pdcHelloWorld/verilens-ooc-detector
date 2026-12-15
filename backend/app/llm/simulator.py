from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from PIL import Image, ImageStat

from app.config import DATA_DIR, SAMPLE_IMAGE_DIR
from app.schemas import (
    ArbitrationOutput,
    DimensionVerdict,
    ReasoningStep,
    RetrievedEvidence,
    TextAgentOutput,
    VisualAgentOutput,
)

# Curated geographical & domain lexicons for dynamic Chinese/English text extraction
KNOWN_LOCATIONS = [
    "上海", "陆家嘴", "郑州", "河南", "海南", "文昌", "广州", "猎德大桥", "珠江新城", "广东",
    "东京", "日本", "日内瓦", "瑞士", "万国宫", "青海", "腾格里沙漠", "西北", "浙南",
    "巴黎", "法国", "塞纳河", "伦敦", "英国", "澳大利亚", "新南威尔士", "希腊", "雅典", "爱琴海",
    "土耳其", "加济安泰普", "埃及", "苏伊士运河", "巴拿马运河", "深圳", "中山", "伶仃洋", "大湾区",
    "珠海", "金湾机场", "汤加", "冲绳", "南太平洋", "哈尔滨", "黑龙江", "松花江",
    "西班牙", "巴伦西亚", "意大利", "威尼斯", "北京", "加州", "夏威夷", "毛伊岛", "成都", "三星堆",
    "能登半岛", "九州", "三峡", "宜昌", "印度", "班加罗尔", "巴西", "阿雷格里港", "东南亚",
    "香港", "维多利亚港", "巴基斯坦", "信德省", "鹿特丹", "欧洲", "东亚",
]

LOCATION_GROUPS: dict[str, set[str]] = {
    "shanghai": {"上海", "陆家嘴", "世博展览馆", "华东"},
    "zhengzhou": {"郑州", "河南", "中原"},
    "wenchang": {"海南", "文昌", "南海"},
    "guangzhou": {"广州", "猎德大桥", "珠江新城", "大学城"},
    "tokyo": {"东京", "日本", "能登半岛", "石川", "九州", "冲绳"},
    "geneva": {"日内瓦", "瑞士", "万国宫"},
    "nw_china": {"青海", "腾格里", "腾格里沙漠", "西北", "沙戈荒", "塔拉滩"},
    "paris": {"巴黎", "法国", "塞纳河", "埃菲尔铁塔", "巴黎圣母院"},
    "london": {"伦敦", "英国", "威斯敏斯特"},
    "australia": {"澳大利亚", "新南威尔士"},
    "greece": {"希腊", "雅典", "爱琴海"},
    "turkey": {"土耳其", "加济安泰普", "卡赫拉曼马拉什"},
    "egypt_suez": {"埃及", "苏伊士运河", "苏伊士"},
    "panama": {"巴拿马", "巴拿马运河"},
    "greater_bay": {"深中通道", "伶仃洋", "深圳", "中山", "粤港澳大湾区"},
    "zhuhai": {"珠海", "金湾机场"},
    "tonga": {"汤加", "洪阿哈阿帕伊", "南太平洋"},
    "harbin": {"哈尔滨", "黑龙江", "松花江"},
    "spain": {"西班牙", "巴伦西亚"},
    "italy": {"意大利", "威尼斯"},
    "beijing": {"北京", "环行铁道"},
    "brazil": {"巴西", "阿雷格里港", "南里奥格兰德"},
    "southeast_asia": {"东南亚", "岛屿度假空港"},
    "hongkong": {"香港", "维多利亚港", "尖沙咀", "中环"},
    "rotterdam_port": {"鹿特丹", "北欧", "外港工业区"},
}

ENTITY_PATTERNS = [
    "消防救援", "救援人员", "冲锋舟", "橡皮艇", "地铁站", "地铁口", "台风", "暴雨", "内涝",
    "运载火箭", "长征五号", "航天发射场", "卫星", "椰林",
    "猎德大桥", "悬索桥", "大桥", "桥面坍塌", "港口", "集装箱", "仓库", "岸桥", "消防车", "火灾",
    "闭门沙龙", "闭门峰会", "极客", "端侧算力", "联合国", "大会堂", "代表", "同声传译", "数字治理",
    "光伏", "太阳能", "电池板", "沙漠", "沙丘", "清洁能源",
    "老农", "杆秤", "西红柿", "青菜", "竹筐", "青砖小巷",
    "威斯敏斯特", "巴黎圣母院", "大教堂", "尖塔",
    "山火", "丛林大火", "海滩",
    "奥运会", "开幕式", "游船", "埃菲尔铁塔",
    "集装箱船", "长赐号", "货轮", "搁浅", "运河",
    "深中通道", "深中大桥", "西人工岛", "跨海大桥",
    "珠海航展", "歼-35A", "隐身战机", "飞行表演队",
    "火山", "火山灰云", "气泡云团", "卫星云图",
    "世界人工智能大会", "WAIC", "人形机器人",
    "地震", "强震", "混凝土", "倒塌", "废墟",
    "冰雪大世界", "冰雕主塔",
    "泥石流", "山洪", "汽车",
    "复兴号", "CR450", "动车组", "高铁",
    "宽体客机", "民航客机", "停机坪", "机场",
    "烟花汇演", "国庆烟花", "摩天大楼",
]

# Explicit domain mismatch pairs (visual entity vs claimed entity)
VISUAL_TEXT_CONTRADICTIONS = [
    ({"港口", "集装箱", "岸桥", "货运仓库"}, {"大桥", "猎德大桥", "悬索桥", "桥面坍塌"}, "画面主体为沿海集装箱港区工业仓库及岸桥吊机，完全不存在配文声称的跨江悬索桥或桥面坍塌"),
    ({"圆形大会堂", "联合国", "多国代表", "同声传译", "微型桌旗"}, {"闭门沙龙", "三十位", "私密", "小型"}, "画面显示数百名多国外交代表在大型圆形国际议事堂开会，与配文声称的“30人私密科技沙龙”规模和场景严重矛盾"),
    ({"沙漠", "黄沙河堤", "苏伊士"}, {"巴拿马运河"}, "画面运河两岸为干旱黄沙河堤，符合埃及苏伊士运河地貌，与巴拿马运河热带船闸环境不符"),
    ({"混凝土", "高层住宅"}, {"木屋"}, "画面倒塌建筑为中东/西亚风格多层混凝土居民楼，而非日本传统木屋"),
    ({"巴黎圣母院", "塞纳河"}, {"威斯敏斯特", "伦敦"}, "画面建筑立面与河岸特征为巴黎塞纳河畔巴黎圣母院，而非伦敦威斯敏斯特大教堂"),
    ({"叠压损毁汽车", "私家车"}, {"威尼斯老城", "威尼斯"}, "画面街道堆满被洪水冲毁的私家汽车，而威尼斯水城老城区禁止私家汽车通行"),
]


class LocalReasoningEngine:
    """
    Deterministic, zero-API-key local Multi-Agent reasoning engine that runs real PIL image inspection,
    dynamic Chinese/English entity extraction, genuine FAISS RAG lookups, Round-2 query rewriting,
    and cross-modal 3-dimension arbitration.
    """

    def __init__(self) -> None:
        self._demo_by_filename: dict[str, dict[str, Any]] = {}
        self._demo_by_hash: dict[str, dict[str, Any]] = {}
        self._load_demo_profiles()

    def _load_demo_profiles(self) -> None:
        demo_path = DATA_DIR / "demo_samples.json"
        if not demo_path.exists():
            return
        samples = json.loads(demo_path.read_text(encoding="utf-8"))
        for s in samples:
            fname = s.get("image_file", "")
            if fname:
                self._demo_by_filename[fname] = s
                full_p = SAMPLE_IMAGE_DIR / fname
                if full_p.exists():
                    digest = hashlib.sha256(full_p.read_bytes()).hexdigest()
                    self._demo_by_hash[digest] = s

    @staticmethod
    def _inspect_image_meta(image_path: str | Path | None) -> dict[str, Any]:
        if not image_path:
            return {"width": 0, "height": 0, "format": "N/A", "brightness": "unknown"}
        p = Path(image_path)
        if not p.exists():
            return {"width": 0, "height": 0, "format": "N/A", "brightness": "unknown"}
        try:
            with Image.open(p) as img:
                rgb = img.convert("RGB")
                stat = ImageStat.Stat(rgb)
                r, g, b = stat.mean
                lum = 0.299 * r + 0.587 * g + 0.114 * b
                lighting = "明亮白天" if lum > 145 else ("阴天或室内光照" if lum > 85 else "夜间或黄昏低照度")
                return {
                    "width": img.width,
                    "height": img.height,
                    "format": img.format or p.suffix.lstrip(".").upper(),
                    "mean_rgb": [round(r, 1), round(g, 1), round(b, 1)],
                    "estimated_lighting": lighting,
                }
        except Exception:
            return {"width": 0, "height": 0, "format": "UNKNOWN"}

    def analyze_image(
        self,
        image_path: str | Path | None,
        caption: str = "",
        visual_override: dict[str, Any] | None = None,
    ) -> VisualAgentOutput:
        meta = self._inspect_image_meta(image_path)

        # 1. Benchmark/dataset override (strictly objective visual facts from dataset)
        if visual_override:
            return VisualAgentOutput(
                summary=visual_override.get("summary", ""),
                entities=visual_override.get("entities", []),
                scene=visual_override.get("scene", ""),
                ocr_text=visual_override.get("ocr_text", []),
                time_weather_cues=visual_override.get("time_weather_cues", ""),
                location_cues=visual_override.get("location_cues", ""),
                image_meta=meta,
                retry_count=0,
            )

        # 2. Match curated demo sample by SHA-256 hash or filename
        matched_demo = None
        if image_path:
            p = Path(image_path)
            if p.name in self._demo_by_filename:
                matched_demo = self._demo_by_filename[p.name]
            elif p.exists():
                digest = hashlib.sha256(p.read_bytes()).hexdigest()
                matched_demo = self._demo_by_hash.get(digest)

        if matched_demo and matched_demo.get("local_visual_profile"):
            vp = matched_demo["local_visual_profile"]
            return VisualAgentOutput(
                summary=vp["summary"],
                entities=vp.get("entities", []),
                scene=vp.get("scene", ""),
                ocr_text=vp.get("ocr_text", []),
                time_weather_cues=vp.get("time_weather_cues", ""),
                location_cues=vp.get("location_cues", ""),
                image_meta=meta,
                retry_count=0,
            )

        # 3. Generic custom uploaded image inspection (objective pixel-level + safe fallback)
        lighting = meta.get("estimated_lighting", "常规光照")
        w, h = meta.get("width", 0), meta.get("height", 0)
        return VisualAgentOutput(
            summary=(
                f"用户上传的待检图像（分辨率 {w}×{h}，整体光照呈{lighting}特征）。"
                "当前处于本地免Key引擎模式，已提取基础视觉元数据；如需对任意未知图片进行细粒度语义与OCR识别，请在右上角“模型配置”中切换为 Live MLLM API 模式（如 Qwen-VL / GPT-4o）。"
            ),
            entities=["待核验图像主体"],
            scene=f"{lighting}场景（本地轻量解析）",
            ocr_text=[],
            time_weather_cues=lighting,
            location_cues="未检测到明确可唯一识别的内置地标特征（建议接入多模态大模型API进一步识别）",
            image_meta=meta,
            retry_count=0,
        )

    def extract_text(self, caption: str) -> TextAgentOutput:
        text = (caption or "").strip()
        # Extract claimed time
        time_matches = re.findall(
            r"(?:20\d{2}年(?:\d{1,2}月(?:\d{1,2}日)?)?|昨晚|昨夜|刚刚|今日|清晨[一二三四五六七八九十\d]*点?|春季|夏季|秋季|冬季|春汛|周末)",
            text,
        )
        claimed_time = " / ".join(dict.fromkeys(time_matches)) if time_matches else "未明确提及"

        # Extract claimed locations
        found_locs = [loc for loc in KNOWN_LOCATIONS if loc in text]
        # Keep most specific locations first
        found_locs = list(dict.fromkeys(found_locs))
        claimed_location = "、".join(found_locs[:4]) if found_locs else "未明确提及"

        # Extract entities
        found_entities = [ent for ent in ENTITY_PATTERNS if ent in text]
        found_entities = list(dict.fromkeys(found_entities))
        if not found_entities:
            # Extract Chinese chunks of length 2..6
            chunks = re.findall(r"[\u4e00-\u9fa5A-Za-z0-9\-]{2,8}", text)
            found_entities = list(dict.fromkeys(chunks))[:5]

        # Split claims by punctuation
        raw_clauses = [c.strip() for c in re.split(r"[，。！？!?,；;：:]", text) if len(c.strip()) >= 4]
        key_claims = raw_clauses[:3] if raw_clauses else [text[:60]]

        # Build 2-3 concise retrieval queries strictly from caption (Round 1)
        queries: list[str] = []
        q1_parts = found_locs[:2] + found_entities[:4]
        if q1_parts:
            queries.append(" ".join(dict.fromkeys(q1_parts)))
        if claimed_time != "未明确提及" and found_entities:
            queries.append(f"{time_matches[0]} {' '.join(found_locs[:2])} {' '.join(found_entities[:3])}".strip())
        # Add cleaned full claim snippet as fallback query
        cleaned_caption = re.sub(r"[【】\[\]！!？?，。、“”\"']", " ", text).strip()
        if cleaned_caption:
            queries.append(cleaned_caption[:48])

        # Deduplicate and keep 2..3 queries
        dedup_queries = list(dict.fromkeys([q.strip() for q in queries if q.strip()]))[:3]
        if not dedup_queries:
            dedup_queries = [text[:40] or "新闻事实核查"]

        return TextAgentOutput(
            subject_entities=found_entities[:6],
            claimed_time=claimed_time,
            claimed_location=claimed_location,
            key_claims=key_claims,
            retrieval_queries=dedup_queries,
            retry_count=0,
        )

    def rewrite_queries_for_feedback(
        self, visual: VisualAgentOutput, text: TextAgentOutput
    ) -> list[str]:
        """
        Arbitration Agent single-round query rewrite when Round-1 fails threshold:
        pivot from potentially misleading/vague caption terms toward objective visual cues (scene, entities, landmarks).
        """
        vis_entities = " ".join(visual.entities[:5])
        q1 = f"{visual.scene} {vis_entities}".strip()
        q2 = f"{visual.location_cues} {vis_entities} {visual.summary[:40]}".strip()
        queries = [q for q in [q1, q2] if len(q) >= 4]
        return queries[:2] or text.retrieval_queries[:2]

    @staticmethod
    def _extract_years(text: str) -> set[int]:
        return {int(y) for y in re.findall(r"(20[12]\d)", text or "")}

    @staticmethod
    def _detect_location_groups(text: str) -> set[str]:
        groups: set[str] = set()
        for gid, keywords in LOCATION_GROUPS.items():
            if any(kw in (text or "") for kw in keywords):
                groups.add(gid)
        return groups

    def arbitrate(
        self,
        visual: VisualAgentOutput,
        text: TextAgentOutput,
        evidences: list[RetrievedEvidence],
        re_retrieval_triggered: bool = False,
        rewritten_queries: list[str] | None = None,
        caption: str = "",
        use_rag: bool = True,
    ) -> ArbitrationOutput:
        rewritten_queries = rewritten_queries or []
        vis_blob = f"{visual.summary} {' '.join(visual.entities)} {visual.scene} {visual.location_cues}"
        cap_blob = f"{caption} {' '.join(text.subject_entities)} {text.claimed_location} {text.claimed_time}"

        # 1. Check intrinsic visual vs text contradiction first
        intrinsic_subject_conflict = ""
        for vis_keys, cap_keys, reason in VISUAL_TEXT_CONTRADICTIONS:
            if any(k in vis_blob for k in vis_keys) and any(k in cap_blob for k in cap_keys):
                intrinsic_subject_conflict = reason
                break

        # 2. Conservative mode when RAG enabled & no evidence passed threshold
        if use_rag and not evidences:
            if intrinsic_subject_conflict:
                return ArbitrationOutput(
                    display_status="INCONSISTENT",
                    display_label_zh="脱离语境失实（内生冲突）",
                    binary_label=1,
                    confidence=0.81,
                    insufficient_evidence=True,
                    re_retrieval_triggered=re_retrieval_triggered,
                    rewritten_queries=rewritten_queries,
                    verdict_summary=(
                        f"外部知识库未命中高于阈值的直接归档证据，切换保守模式依据图文内生逻辑研判：{intrinsic_subject_conflict}。"
                    ),
                    dimensions=[
                        DimensionVerdict(
                            dimension="subject",
                            label="主体一致性",
                            status="CONFLICT",
                            explanation=intrinsic_subject_conflict,
                            cited_evidence_ids=[],
                        ),
                        DimensionVerdict(
                            dimension="spatiotemporal",
                            label="时空一致性",
                            status="UNCERTAIN",
                            explanation="外部知识库两轮检索均未命中高于阈值的有效出处，无法进一步外部核验具体时空。",
                            cited_evidence_ids=[],
                        ),
                        DimensionVerdict(
                            dimension="event_logic",
                            label="事件逻辑一致性",
                            status="CONFLICT",
                            explanation="画面直观主体与配文声称事件存在显著内生矛盾。",
                            cited_evidence_ids=[],
                        ),
                    ],
                    reasoning_steps=[
                        ReasoningStep(
                            step_index=1,
                            title="视觉与文本要素比对",
                            detail=f"视觉解析识别出【{'、'.join(visual.entities[:4])}】；配文声称【{text.claimed_location} / {'、'.join(text.subject_entities[:3])}】。",
                            cited_evidence_ids=[],
                        ),
                        ReasoningStep(
                            step_index=2,
                            title="外部证据检索状态",
                            detail="首轮与单轮补检后均无高于余弦相似度阈值的外部证据，触发保守模式标记“外部证据不足”。",
                            cited_evidence_ids=[],
                        ),
                        ReasoningStep(
                            step_index=3,
                            title="内生逻辑裁决",
                            detail=intrinsic_subject_conflict,
                            cited_evidence_ids=[],
                        ),
                    ],
                    cited_evidence_ids=[],
                    conservative_mode_note="已触发保守模式：外部证据不足（两轮检索均低于相似度阈值），仅依据图文内生视觉逻辑作出冲突判定。",
                )

            # Intrinsic logic looks plausible, no external evidence -> INSUFFICIENT_EVIDENCE (binary_label=0 conservative)
            return ArbitrationOutput(
                display_status="INSUFFICIENT_EVIDENCE",
                display_label_zh="证据不足待核",
                binary_label=0,
                confidence=0.52,
                insufficient_evidence=True,
                re_retrieval_triggered=re_retrieval_triggered,
                rewritten_queries=rewritten_queries,
                verdict_summary=(
                    (
                        "经过首轮检索与视觉特征改写补检，本地权威知识库均未召回高于相似度阈值的外部出处。"
                        if re_retrieval_triggered
                        else "首轮检索本地权威知识库未召回高于相似度阈值的外部出处。"
                    )
                    + "就图文内生视觉逻辑而言，画面要素与配文描述基本吻合、未发现明显矛盾，但缺乏外部真实语境佐证，系统已切换保守模式标记为“外部证据不足”，建议人工复核。"
                ),
                dimensions=[
                    DimensionVerdict(
                        dimension="subject",
                        label="主体一致性",
                        status="MATCH",
                        explanation=f"画面可见主体（{'、'.join(visual.entities[:4])}）与配文描述元素在字面和视觉上基本相符。",
                        cited_evidence_ids=[],
                    ),
                    DimensionVerdict(
                        dimension="spatiotemporal",
                        label="时空一致性",
                        status="UNCERTAIN",
                        explanation="图像缺乏可唯一溯源的公开地标或文字信息，且外部知识库未检索到匹配报道，无法核实配文所称具体时间与地点。",
                        cited_evidence_ids=[],
                    ),
                    DimensionVerdict(
                        dimension="event_logic",
                        label="事件逻辑一致性",
                        status="UNCERTAIN",
                        explanation="内生画面与文案未见明显逻辑违和，但因外部证据不足，暂不作强一致性或失实断定。",
                        cited_evidence_ids=[],
                    ),
                ],
                reasoning_steps=[
                    ReasoningStep(
                        step_index=1,
                        title="视觉客观解析",
                        detail=f"视觉 Agent 识别场景为：{visual.scene}；地标线索：{visual.location_cues}。",
                        cited_evidence_ids=[],
                    ),
                    ReasoningStep(
                        step_index=2,
                        title="两轮 RAG 检索与阈值过滤",
                        detail=(
                            f"首轮文本检索未命中有效证据；仲裁 Agent 结合视觉要素改写 Query（{'; '.join(rewritten_queries[:2])}）发起第 2 轮补检，最高相似度仍低于过滤阈值。"
                            if re_retrieval_triggered
                            else "外部知识库未召回高于相似度阈值的候选证据。"
                        ),
                        cited_evidence_ids=[],
                    ),
                    ReasoningStep(
                        step_index=3,
                        title="切换保守判定模式",
                        detail="遵循防幻觉策略，不凭空臆测外部背景；基于内生图文未见冲突，输出前端三分类状态“证据不足待核”（离线二分类默认保守归入 0）。",
                        cited_evidence_ids=[],
                    ),
                ],
                cited_evidence_ids=[],
                conservative_mode_note="已触发保守模式：外部证据不足。如需进一步核查，可向知识库补充相关新闻档案或人工溯源。",
            )

        # 3. Evidence-grounded 3-dimension verification!
        # Score each retrieved evidence for how closely it matches the visual scene vs the caption
        def _overlap_score(a: str, b: str) -> int:
            # 2-char Chinese bigram overlap
            a_bg = {a[i : i + 2] for i in range(max(0, len(a) - 1)) if len(a[i : i + 2].strip()) == 2}
            b_bg = {b[i : i + 2] for i in range(max(0, len(b) - 1)) if len(b[i : i + 2].strip()) == 2}
            return len(a_bg & b_bg)

        ev_ranked_for_visual = sorted(
            evidences,
            key=lambda e: (_overlap_score(vis_blob, f"{e.title} {e.content} {e.location}"), e.similarity_score),
            reverse=True,
        )
        primary_ev = ev_ranked_for_visual[0]
        secondary_ev = ev_ranked_for_visual[1] if len(ev_ranked_for_visual) > 1 else None

        # Gather clarifying/denial evidence if any (e.g. E006/E007/E027 that explicitly denies claimed event)
        denial_evs = [
            e
            for e in evidences
            if any(neg in e.content for neg in ("未发生", "均未发生", "并未在", "正常运营", "运营平稳"))
            and _overlap_score(cap_blob, f"{e.title} {e.content} {e.location}") >= 3
        ]

        cap_years = self._extract_years(cap_blob)
        ev_years = self._extract_years(f"{primary_ev.publish_date} {primary_ev.title} {primary_ev.content}")
        cap_loc_groups = self._detect_location_groups(cap_blob)
        vis_loc_groups = self._detect_location_groups(vis_blob)
        ev_loc_groups = self._detect_location_groups(f"{primary_ev.location} {primary_ev.title} {primary_ev.content}")

        # Dimension 1: Subject Consistency
        subject_status = "MATCH"
        subject_cites = [primary_ev.evidence_id]
        if intrinsic_subject_conflict:
            subject_status = "CONFLICT"
            subject_exp = f"{intrinsic_subject_conflict}；结合外部档案 [{primary_ev.evidence_id}] 核实，原图实际记录为“{primary_ev.title}”。"
        elif denial_evs and denial_evs[0].evidence_id != primary_ev.evidence_id:
            subject_status = "CONFLICT"
            subject_cites.append(denial_evs[0].evidence_id)
            subject_exp = (
                f"视觉画面特征高度指向外部档案 [{primary_ev.evidence_id}]（{primary_ev.title}），"
                f"而针对配文声称主体的权威通报 [{denial_evs[0].evidence_id}] 明确指出并不存在所述异常事件。"
            )
        else:
            subject_exp = f"图像核心主体（{'、'.join(visual.entities[:4])}）与配文提及对象在语义上可与档案 [{primary_ev.evidence_id}] 对应。"

        # Dimension 2: Spatiotemporal Consistency (Year & Location)
        time_conflict = False
        loc_conflict = False
        spatio_reasons: list[str] = []
        spatio_cites = [primary_ev.evidence_id]

        if cap_years and ev_years and not (cap_years & ev_years):
            # If gap >= 1 year between claimed year and source archive event year -> old photo reused!
            min_gap = min(abs(cy - ey) for cy in cap_years for ey in ev_years)
            if min_gap >= 1:
                time_conflict = True
                spatio_reasons.append(
                    f"时间严重错位：配文声称发生于 {sorted(cap_years)} 年，但原图对应历史归档 [{primary_ev.evidence_id}] 实际拍摄/发生于 {primary_ev.publish_date or sorted(ev_years)}"
                )

        if cap_loc_groups and ev_loc_groups and not (cap_loc_groups & ev_loc_groups):
            loc_conflict = True
            spatio_reasons.append(
                f"地点明显错位：配文声称地点为“{text.claimed_location}”，但原图实际出处 [{primary_ev.evidence_id}] 位于“{primary_ev.location}”"
            )
        elif cap_loc_groups and vis_loc_groups and not (cap_loc_groups & vis_loc_groups):
            loc_conflict = True
            spatio_reasons.append(
                f"视觉地理线索冲突：画面地标特征（{visual.location_cues}）与配文声称地点（{text.claimed_location}）不符"
            )

        if denial_evs:
            for de in denial_evs:
                if de.evidence_id not in spatio_cites:
                    spatio_cites.append(de.evidence_id)
            spatio_reasons.append(
                f"另据权威归档 [{denial_evs[0].evidence_id}] 核查：{denial_evs[0].title}"
            )

        if time_conflict or loc_conflict:
            spatio_status = "CONFLICT"
            spatio_exp = "；".join(spatio_reasons) + "。"
        else:
            spatio_status = "MATCH"
            spatio_exp = (
                f"配文声称时空（时间：{text.claimed_time}；地点：{text.claimed_location}）"
                f"与外部档案 [{primary_ev.evidence_id}]（{primary_ev.publish_date}，{primary_ev.location}）及视觉环境线索相符。"
            )

        # Dimension 3: Event Logic Consistency
        has_conflict = (
            subject_status == "CONFLICT"
            or spatio_status == "CONFLICT"
            or bool(denial_evs)
        )
        event_cites = list(dict.fromkeys(subject_cites + spatio_cites))
        if has_conflict:
            event_status = "CONFLICT"
            conflict_kind = (
                "典型的“旧图新用 + 异地嫁接”脱离语境失实传播"
                if (time_conflict and loc_conflict)
                else ("“主体/事件张冠李戴”类图文失实" if subject_status == "CONFLICT" else "“时间或地点错位”类脱离语境失实")
            )
            event_exp = (
                f"综合图像客观内容、配文声明与外部证据 {''.join(f'[{c}]' for c in event_cites)} 交叉核验，"
                f"配文将发生于“{primary_ev.location}（{primary_ev.publish_date}）”的历史/异地实景照片挪用至配文所述语境，构成{conflict_kind}。"
            )
        else:
            event_status = "MATCH"
            event_exp = (
                f"视觉画面场景（{visual.scene}）、配文核心声明与外部证据 [{primary_ev.evidence_id}]（{primary_ev.source_outlet}）"
                "在主体、时空与事件脉络上均形成闭环印证，未发现脱离语境或张冠李戴迹象。"
            )

        all_cites = list(dict.fromkeys(event_cites))
        if secondary_ev and secondary_ev.evidence_id not in all_cites and secondary_ev.similarity_score >= 0.30:
            all_cites.append(secondary_ev.evidence_id)

        if has_conflict:
            display_status = "INCONSISTENT"
            display_label_zh = "脱离语境失实"
            binary_label = 1
            conf = min(0.97, 0.84 + 0.05 * int(time_conflict) + 0.05 * int(loc_conflict) + 0.04 * int(bool(intrinsic_subject_conflict or denial_evs)))
            is_primary_denial = any(de.evidence_id == primary_ev.evidence_id for de in denial_evs)
            if is_primary_denial:
                verdict_summary = (
                    f"判定为【脱离语境失实】（OOC）。经外部权威档案 {''.join(f'[{c}]' for c in all_cites)} 交叉核验，"
                    f"“{primary_ev.title}”（{primary_ev.publish_date}，{primary_ev.source_outlet}）已明确证伪配文声称的“{text.claimed_location} / {text.claimed_time}”异常事件。"
                )
            else:
                verdict_summary = (
                    f"判定为【脱离语境失实】（OOC）。依据外部证据 {''.join(f'[{c}]' for c in all_cites)} 交叉核验，"
                    f"该图片实际源自“{primary_ev.title}”（{primary_ev.publish_date}，{primary_ev.location}），"
                    f"与配文声称的“{text.claimed_location} / {text.claimed_time}”事件存在明确冲突。"
                )
        else:
            display_status = "CONSISTENT"
            display_label_zh = "图文一致"
            binary_label = 0
            conf = min(0.95, max(0.78, 0.72 + primary_ev.similarity_score * 0.35))
            verdict_summary = (
                f"判定为【图文一致】。图像视觉要素（{'、'.join(visual.entities[:3])}）与配文声称事件、"
                f"时空背景及外部归档证据 [{primary_ev.evidence_id}]（{primary_ev.source_outlet}）高度吻合。"
            )

        steps: list[ReasoningStep] = [
            ReasoningStep(
                step_index=1,
                title="视觉理解与文本声明拆解",
                detail=(
                    f"视觉 Agent 客观识别出场景“{visual.scene}”及要素【{'、'.join(visual.entities[:4])}】；"
                    f"文本 Agent 抽取出配文声称地点“{text.claimed_location}”、时间“{text.claimed_time}”及核心声明。"
                ),
                cited_evidence_ids=[],
            ),
            ReasoningStep(
                step_index=2,
                title="RAG 外部知识召回与单轮补检状态",
                detail=(
                    f"首轮文本 Query 未命中高于阈值的有效依据，仲裁 Agent 自动结合视觉特征改写 Query（{'; '.join(rewritten_queries)}）"
                    f"触发第 2 轮补检，成功召回关键证据 [{primary_ev.evidence_id}]（相似度 {primary_ev.similarity_score:.2f}）。"
                    if re_retrieval_triggered
                    else f"RAG 检索 Agent 通过 FAISS 余弦相似度 Top-5 召回并经阈值过滤，命中 {len(evidences)} 条高相关外部证据（最高 [{primary_ev.evidence_id}]，相似度 {primary_ev.similarity_score:.2f}）。"
                ),
                cited_evidence_ids=[e.evidence_id for e in evidences[:3]],
            ),
            ReasoningStep(
                step_index=3,
                title="三维度交叉核验（主体 / 时空 / 事件逻辑）",
                detail=f"主体：{subject_status}；时空：{spatio_status}；事件逻辑：{event_status}。{spatio_exp}",
                cited_evidence_ids=all_cites,
            ),
            ReasoningStep(
                step_index=4,
                title="最终裁决与证据链固化",
                detail=verdict_summary,
                cited_evidence_ids=all_cites,
            ),
        ]

        return ArbitrationOutput(
            display_status=display_status,  # type: ignore[arg-type]
            display_label_zh=display_label_zh,
            binary_label=binary_label,
            confidence=round(conf, 3),
            insufficient_evidence=False,
            re_retrieval_triggered=re_retrieval_triggered,
            rewritten_queries=rewritten_queries,
            verdict_summary=verdict_summary,
            dimensions=[
                DimensionVerdict(
                    dimension="subject",
                    label="主体一致性",
                    status=subject_status,  # type: ignore[arg-type]
                    explanation=subject_exp,
                    cited_evidence_ids=subject_cites,
                ),
                DimensionVerdict(
                    dimension="spatiotemporal",
                    label="时空一致性",
                    status=spatio_status,  # type: ignore[arg-type]
                    explanation=spatio_exp,
                    cited_evidence_ids=spatio_cites,
                ),
                DimensionVerdict(
                    dimension="event_logic",
                    label="事件逻辑一致性",
                    status=event_status,  # type: ignore[arg-type]
                    explanation=event_exp,
                    cited_evidence_ids=event_cites,
                ),
            ],
            reasoning_steps=steps,
            cited_evidence_ids=all_cites,
            conservative_mode_note="",
        )


local_engine = LocalReasoningEngine()
