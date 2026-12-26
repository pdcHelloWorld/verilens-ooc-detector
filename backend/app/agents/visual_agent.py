from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from app.agents.context import SharedContext
from app.llm.client import mllm_client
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


TARGETED_VISUAL_VERIFY_PROMPT = """你是图文失实信息检测系统的“视觉理解 Agent（第2轮·对抗式定向像素复核模块）”。
第1轮你是在完全屏蔽配文的情况下做客观盲视解析的；现在仲裁 Agent 发起了单轮跨模态反馈，请你将【原图像素】、【第1轮盲视客观观察】与【待核验配文声称】逐项进行对抗式事实核查。

【重要警告：严防顺从偏误（Anti-Sycophancy）】
配文很可能是“移花接木（Out-of-Context）”的虚假配文！**绝对不要因为配文点名了某知名人物、某部电影或某场著名活动，就推翻你第1轮客观看到的肤色/族裔、面部特征、时代服装、道具或场馆，去强行附和配文！**

【四项通用像素级硬矛盾（HARD_CONFLICT）核查清单】：
只要你在当前图片像素中发现至少一项**客观可证伪的硬矛盾**，就应果断判定 `visual_verdict: "HARD_CONFLICT"`：
1. **公众人物 / 角色身份与时代造型矛盾**：配文点名知名公众人物、合影对象、著名演员或特定影视作品角色，但画面中清晰可见的人物面部特征、族裔、年龄段、发型、服装年代或标志性道具（如复古年代车辆/烟具/历史礼服 vs 现代设定）明显属于另一人物或另一部作品。
2. **拍摄形态与主体身份语境矛盾**：画面拍摄形态与配文声称的主体身份明显不符（例如纯灰底便服/卫衣的警方嫌疑人入狱登记照 mugshot 被用于配文描述正在执勤出警的警官，或正式外交/庭审场景被配以无关娱乐活动）。
3. **核心可视动作与关键道具缺失矛盾**：配文直接描述画面正在呈现的核心主体动作或中心视觉物件（如“某人正在发表演讲”“某人正在观看视频监控屏幕上的远程证人作证”“手举奖杯庆祝”），但清晰构图的画面中根本不存在该核心主体/讲台/屏幕/关键道具，实为完全不同的远景开场秀、体育娱乐演出或无关会议。
4. **标志性地标 / 场馆特征与明显昼夜冲突**：著名城市天际线轮廓、标志性政府或议会厅内部陈设（如特定桌布、标识、建筑外观）以及明显昼夜光照（纯黑深夜 vs 黄昏/白天）与配文声称地点或时间存在直接冲突。

【严格防误报护栏（何时必须判定 `COMPATIBLE`）】：
- **不因修辞或未入镜前因误判**：配文包含新闻惯用比喻、事件前因或背景交代（如“途中发生口角”“此前曾引发争议”），只要画面呈现的核心人物与主活动现场相容，必须判 `COMPATIBLE`。
- **不对低知名度人物或模糊远景盲猜人脸**：若画面人物为普通民众/地方官员或处于侧脸/背影/人群中，只要性别、年龄段、族裔、服饰与场合均兼容，必须判 `COMPATIBLE`。
- **不凭通用讲台/特写照臆测年份**：仅凭人物肖像或普通室内演讲难以证伪“近期/某年”等时间词时，只要外貌与身份不矛盾，必须判 `COMPATIBLE`。

请严格输出纯 JSON（不要输出额外解释）：
{
  "visual_verdict": "HARD_CONFLICT | COMPATIBLE",
  "confidence": 0.0~1.0之间的浮点数,
  "checked_claims": ["逐条核验的关键视觉声称（人物身份/拍摄形态/核心动作与道具/场馆与时代）"],
  "key_findings": ["结合原图像素与首轮盲视观察的具体客观发现，每条 15~55 字"],
  "contradiction_summary": "若为 HARD_CONFLICT，一句话点明最确凿的像素矛盾；若为 COMPATIBLE 则留空字符串"
}"""


class VisualAgent:
    name = "visual_agent"
    title = "视觉理解 Agent"

    async def run(self, ctx: SharedContext) -> VisualAgentOutput:
        t0 = time.perf_counter()
        if not mllm_client.is_live_ready():
            raise RuntimeError("请先在模型配置中填入 API Key")
        if not ctx.image_path or not ctx.image_path.exists():
            raise RuntimeError("待核验图片不存在，请重新上传或选择素材。")

        user_prompt = "请客观精细解析这张待核验图片的人物外貌与动作、场景环境、画面文字(OCR)及可辨识地标/公众人物线索，严格按 JSON 返回。"
        parsed, retries = await mllm_client.chat_json(
            system_prompt=VISUAL_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            image_path=ctx.image_path,
            use_vision=True,
            temperature=0.1,
        )
        meta = _inspect_image_meta(ctx.image_path)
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

        result.latency_ms = max(1, int((time.perf_counter() - t0) * 1000))
        ctx.visual_output = result
        return result

    async def verify_targeted(self, ctx: SharedContext) -> dict[str, Any]:
        """
        Round-2 Feedback: Contrastive Anti-Sycophancy Targeted Pixel Re-Inspection.
        Anchors on the blind Round-1 observation while re-examining the raw photograph against
        the caption's concrete verifiable visual claims.
        """
        t0 = time.perf_counter()
        if not mllm_client.is_live_ready():
            raise RuntimeError("请先在模型配置中填入 API Key")
        if ctx.image_path and ctx.image_path.exists():
            claims = ctx.text_output.key_claims if ctx.text_output else []
            entities = ctx.text_output.subject_entities if ctx.text_output else []
            loc = ctx.text_output.claimed_location if ctx.text_output else ""
            claimed_time = ctx.text_output.claimed_time if ctx.text_output else ""
            blind_sum = ctx.visual_output.summary if ctx.visual_output else ""
            blind_ent = ctx.visual_output.entities if ctx.visual_output else []
            blind_ocr = ctx.visual_output.ocr_text if ctx.visual_output else []
            user_prompt = (
                f"【第1轮盲视客观观察（未受配文污染的原始视觉记录）】：\n"
                f"- 画面摘要：{blind_sum}\n"
                f"- 实体与道具：{blind_ent}\n"
                f"- 画面OCR：{blind_ocr}\n\n"
                f"【待核验配文】：{ctx.caption}\n"
                f"【配文声称主体】：{entities}\n"
                f"【配文声称地点与时间】：{loc} / {claimed_time}\n"
                f"【配文核心声明】：{claims}\n\n"
                "请重新放大审视原图像素，对照第1轮盲视观察与配文声称，逐项核查人物身份/族裔/时代造型、"
                "照片拍摄形态（如是否登记照）、核心可视动作与关键道具是否存在、以及标志性场馆/昼夜是否匹配。"
                "严禁迁就配文强行附和；同时若无确凿硬矛盾或仅涉未入镜背景/修辞则判 COMPATIBLE。严格输出 JSON。"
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
                    "latency_ms": max(1, int((time.perf_counter() - t0) * 1000)),
                }
                ctx.targeted_visual_check = check
                if ctx.visual_output is not None:
                    ctx.visual_output.targeted_visual_check = check
                return check
            except Exception as exc:
                check = {
                    "visual_verdict": "COMPATIBLE",
                    "confidence": 0.5,
                    "checked_claims": claims[:3],
                    "key_findings": [f"定向像素复核调用异常，保守沿用首轮盲视结果（{str(exc)[:60]}）。"],
                    "contradiction_summary": "",
                    "latency_ms": max(1, int((time.perf_counter() - t0) * 1000)),
                }
                ctx.targeted_visual_check = check
                if ctx.visual_output is not None:
                    ctx.visual_output.targeted_visual_check = check
                return check

        check = {
            "visual_verdict": "COMPATIBLE",
            "confidence": 0.5,
            "checked_claims": [],
            "key_findings": ["未找到原图文件，沿用首轮盲视结果。"],
            "contradiction_summary": "",
            "latency_ms": max(1, int((time.perf_counter() - t0) * 1000)),
        }
        ctx.targeted_visual_check = check
        if ctx.visual_output is not None:
            ctx.visual_output.targeted_visual_check = check
        return check


def _inspect_image_meta(image_path: Path | None) -> dict[str, Any]:
    if not image_path or not image_path.exists():
        return {}
    try:
        from PIL import Image

        with Image.open(image_path) as img:
            w, h = img.size
            fmt = img.format or image_path.suffix.lstrip(".").upper()
            return {
                "width": w,
                "height": h,
                "format": fmt,
                "mode": img.mode,
                "file_size_kb": round(image_path.stat().st_size / 1024.0, 1),
            }
    except Exception:
        return {}


def _to_str_list(val: Any) -> list[str]:
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip()]
    if isinstance(val, str) and val.strip():
        return [val.strip()]
    return []
