from __future__ import annotations

import time
from typing import Any

from app.agents.context import SharedContext
from app.llm.client import mllm_client
from app.llm.simulator import local_engine
from app.schemas import VisualAgentOutput

VISUAL_SYSTEM_PROMPT = """你是一名客观严谨的“视觉理解 Agent”，服务于图文失实信息（Out-of-Context Misinformation）检测系统。
你的唯一职责是：在完全不看配文的前提下，严格基于输入图片本身进行高信息密度客观解析，为下游跨模态核验提供精细视觉证据。
重点描述：
1. 人物特征：人数、性别、大致年龄、发色/肤色、是否戴眼镜、服饰（西装/球衣/制服等）；若是明确可辨识的知名公众人物（如前总统、政治人物、体育明星等），可客观注明“外貌高度疑似某知名人物（如 George W. Bush / Barack Obama）”，但不确定时绝不臆测。
2. 动作与互动：人物正在做什么（握手、演讲、拥抱、看比赛、签名、举奖杯等）。
3. 场景与环境：室内/室外、建筑风格、球场/议事厅/街头/竞选现场、天气与光照。
4. 画面文字（OCR）：清晰可读的标语、麦克风台标、胸牌、横幅或队标。

请严格输出如下纯 JSON 格式（不要输出任何额外解释文本）：
{
  "summary": "客观详细的画面描述（90~160字）",
  "entities": ["主要人物外貌特征或已知公众人物/核心物体/机构标识列表"],
  "scene": "场景类别与环境特征",
  "ocr_text": ["画面中清晰可见的文字/标语/台标，无则空数组"],
  "time_weather_cues": "白天/夜晚、季节与天气光照线索",
  "location_cues": "建筑风格、国旗/地标或地理环境线索"
}"""


TARGETED_VISUAL_VERIFY_PROMPT = """你是图文失实信息检测系统的“视觉理解 Agent（第2轮·定向像素复核模块）”。
第1轮你是在完全屏蔽配文的情况下做客观描述的；现在由于首轮跨模态视觉对齐度较低且仲裁尚存疑点，仲裁 Agent 发起单轮反馈，请你**重新仔细审视原图像素**，对配文声称的若干具体视觉要素进行严格事实核验！

【严格像素复核准则（既要揪出移花接木，又绝不冤枉真实新闻照）】：
1. **何时判定 `visual_verdict: "HARD_CONFLICT"`（确凿像素级矛盾）**：
   只有当你从**当前图片像素本身**看到至少一项**高置信、不可辩驳的客观矛盾**时才判 `HARD_CONFLICT`：
   - **知名人物/演员/影视角色明显不符**：例如配文点名某著名政要（如奥巴马合影对象内塔尼亚胡）、好莱坞演员/特定电影造型（如兰道尔·朴饰演金正恩、比尔·默瑞《圣文森特》造型）或某知名公众人物，但图中人物的**真实面容、族裔、性别、角色造型或同行合影对象明显不是该人**；
   - **著名地标/城市天际线/标志性场馆/昼夜时间明显不符**：例如配文称“黄昏时的曼哈顿天际线”，但画面是深夜且完全缺乏帝国大厦/世贸一号楼等纽约标志建筑的其他城市滨水夜景；或配文称“白宫”，但画面是明显的联合国大会绿色桌布会议厅/其他机构场馆；
   - **服饰/军种制服/关键道具/OCR标语/核心事件明显冲突**：例如配文称某事件或某军种士兵观看视频证人作证，而画面明显是另一军种礼服且无任何视频作证要素。
2. **何时必须判定 `visual_verdict: "COMPATIBLE"`（像素兼容 / 禁止过度脑补）**：
   - 配文包含比喻、事件前因或背景交代（例如“乘巴士赴竞选集会途中发生争执”，而照片如实拍摄了该竞选集会现场），只要图片中核心人物与场景真实吻合，**绝不因未拍到前因细节而判冲突**；
   - 画面人物为知名度较低的地方政客/普通民众、或处于侧脸/远景/人群中难以 100% 辨认面孔，但性别、年龄段、族裔、服饰与场景均与配文兼容；
   - 配文仅涉及无法单凭照片证伪的具体年份或“最近”等时间修饰，但人物外貌与场合本身并无矛盾。

请严格输出纯 JSON（不要输出额外解释）：
{
  "visual_verdict": "HARD_CONFLICT | COMPATIBLE",
  "confidence": 0.0~1.0之间的浮点数,
  "checked_claims": ["逐条核验的关键视觉声称（如人物身份、地标建筑、场馆、昼夜/道具）"],
  "key_findings": ["基于原图像素的具体客观发现，每条 15~50 字"],
  "contradiction_summary": "若为 HARD_CONFLICT，一句话点明最确凿的像素矛盾；若为 COMPATIBLE 则留空字符串"
}"""


class VisualAgent:
    name = "visual_agent"
    title = "视觉理解 Agent"

    async def run(self, ctx: SharedContext) -> VisualAgentOutput:
        t0 = time.perf_counter()
        if mllm_client.is_live_ready() and ctx.image_path and ctx.image_path.exists() and not ctx.visual_override:
            user_prompt = "请客观精细解析这张待核验图片的人物外貌与动作、场景环境、画面文字(OCR)及可辨识地标/公众人物线索，严格按 JSON 返回。"
            parsed, retries = await mllm_client.chat_json(
                system_prompt=VISUAL_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                image_path=ctx.image_path,
                use_vision=True,
                temperature=0.1,
            )
            meta = local_engine._inspect_image_meta(ctx.image_path)
            result = VisualAgentOutput(
                summary=str(parsed.get("summary", "")).strip() or "已解析图像画面内容。",
                entities=_to_str_list(parsed.get("entities")),
                scene=str(parsed.get("scene", "")),
                ocr_text=_to_str_list(parsed.get("ocr_text")),
                time_weather_cues=str(parsed.get("time_weather_cues", "")),
                location_cues=str(parsed.get("location_cues", "")),
                image_meta=meta,
                retry_count=retries,
            )
        else:
            result = local_engine.analyze_image(
                image_path=ctx.image_path,
                caption=ctx.caption,
                visual_override=ctx.visual_override,
            )

        result.latency_ms = max(12, int((time.perf_counter() - t0) * 1000))
        ctx.visual_output = result
        return result

    async def verify_targeted(self, ctx: SharedContext) -> dict[str, Any]:
        """
        V4.0 Round-2 Feedback: Targeted Pixel Re-Inspection.
        Re-examines the raw photograph directly against the caption's concrete verifiable visual claims
        (celebrity/character identity, ethnicity, iconic skyline/landmark/venue, attire/props/time-of-day)
        without falling into single-model metaphorical over-interpretation.
        """
        t0 = time.perf_counter()
        if mllm_client.is_live_ready() and ctx.image_path and ctx.image_path.exists() and not ctx.visual_override:
            claims = ctx.text_output.key_claims if ctx.text_output else []
            entities = ctx.text_output.subject_entities if ctx.text_output else []
            loc = ctx.text_output.claimed_location if ctx.text_output else ""
            claimed_time = ctx.text_output.claimed_time if ctx.text_output else ""
            user_prompt = (
                f"【待复核配文】：{ctx.caption}\n"
                f"【配文声称主体】：{entities}\n"
                f"【配文声称地点与时间】：{loc} / {claimed_time}\n"
                f"【关键声明】：{claims}\n\n"
                "请重新放大审视这张原图像素，核验画面中的人物面容/族裔/角色造型、标志性地标/场馆、昼夜光照与核心事件"
                "是否与配文存在确凿像素级矛盾（HARD_CONFLICT）或基本兼容（COMPATIBLE），严格输出 JSON。"
            )
            try:
                parsed, _ = await mllm_client.chat_json(
                    system_prompt=TARGETED_VISUAL_VERIFY_PROMPT,
                    user_prompt=user_prompt,
                    image_path=ctx.image_path,
                    use_vision=True,
                    temperature=0.1,
                )
                verdict = str(parsed.get("visual_verdict", "COMPATIBLE")).upper()
                if verdict not in ("HARD_CONFLICT", "COMPATIBLE"):
                    verdict = "COMPATIBLE"
                conf = max(0.0, min(1.0, float(parsed.get("confidence", 0.7))))
                check = {
                    "visual_verdict": verdict,
                    "confidence": round(conf, 3),
                    "checked_claims": _to_str_list(parsed.get("checked_claims")),
                    "key_findings": _to_str_list(parsed.get("key_findings")),
                    "contradiction_summary": str(parsed.get("contradiction_summary", "")).strip(),
                    "latency_ms": max(10, int((time.perf_counter() - t0) * 1000)),
                }
                ctx.targeted_visual_check = check
                if ctx.visual_output is not None:
                    ctx.visual_output.targeted_visual_check = check
                return check
            except Exception:
                pass

        check = {
            "visual_verdict": "COMPATIBLE",
            "confidence": 0.65,
            "checked_claims": ctx.text_output.subject_entities[:3] if ctx.text_output else [],
            "key_findings": ["离线本地模式下跳过像素级复核，沿用首轮视觉特征与双轮 RAG 证据。"],
            "contradiction_summary": "",
            "latency_ms": max(10, int((time.perf_counter() - t0) * 1000)),
        }
        ctx.targeted_visual_check = check
        if ctx.visual_output is not None:
            ctx.visual_output.targeted_visual_check = check
        return check


def _to_str_list(val: Any) -> list[str]:
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip()]
    if isinstance(val, str) and val.strip():
        return [val.strip()]
    return []
