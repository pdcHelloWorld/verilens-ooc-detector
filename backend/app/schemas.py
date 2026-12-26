from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


class VisualAgentOutput(BaseModel):
    summary: str = Field(..., description="客观画面描述（不臆测未出现背景）")
    entities: list[str] = Field(default_factory=list, description="画面中主要人物/物体/地标")
    scene: str = Field("", description="场景类别与环境特征")
    ocr_text: list[str] = Field(default_factory=list, description="画面可见文字(OCR)")
    time_weather_cues: str = Field("", description="时间、光照、季节与天气线索")
    location_cues: str = Field("", description="建筑风格、地标或地理环境线索")
    image_meta: dict[str, Any] = Field(default_factory=dict, description="图像尺寸与基础元数据")
    targeted_visual_check: dict[str, Any] | None = Field(
        default=None, description="第2轮反馈触发时的视觉定向像素复核结果"
    )
    retry_count: int = Field(0, description="JSON格式约束自动重试次数(最多2次)")
    latency_ms: int = 0


class TextAgentOutput(BaseModel):
    subject_entities: list[str] = Field(default_factory=list, description="配文核心主体与机构")
    claimed_time: str = Field("未明确提及", description="配文声称的时间")
    claimed_location: str = Field("未明确提及", description="配文声称的地点")
    key_claims: list[str] = Field(default_factory=list, description="可核验的关键事件声明")
    retrieval_queries: list[str] = Field(default_factory=list, description="生成的2~3条简明检索Query")
    retry_count: int = 0
    latency_ms: int = 0


class RetrievedEvidence(BaseModel):
    evidence_id: str
    title: str
    content: str
    publish_date: str = ""
    location: str = ""
    source_outlet: str = ""
    source_url: str = ""
    source_type: Literal["knowledge_base", "live_web"] = "knowledge_base"
    similarity_score: float = 0.0
    passed_threshold: bool = False
    round_found: int = 1
    matched_query: str = ""


class RetrievalRoundLog(BaseModel):
    round: int
    queries: list[str]
    top_k_candidates: list[RetrievedEvidence]
    valid_evidences: list[RetrievedEvidence]
    kb_valid_count: int = 0
    web_valid_count: int = 0
    max_similarity: float
    threshold: float
    latency_ms: int = 0


class RetrievalAgentOutput(BaseModel):
    rounds: list[RetrievalRoundLog] = Field(default_factory=list)
    final_evidences: list[RetrievedEvidence] = Field(default_factory=list)
    kb_valid_count: int = 0
    web_valid_count: int = 0
    total_candidates_scanned: int = 0
    re_retrieval_triggered: bool = False
    latency_ms: int = 0


class DimensionVerdict(BaseModel):
    dimension: Literal["subject", "spatiotemporal", "event_logic"]
    label: str
    status: Literal["MATCH", "CONFLICT", "UNCERTAIN"]
    explanation: str
    cited_evidence_ids: list[str] = Field(default_factory=list)


class ReasoningStep(BaseModel):
    step_index: int
    title: str
    detail: str
    cited_evidence_ids: list[str] = Field(default_factory=list)


class ArbitrationOutput(BaseModel):
    display_status: Literal["CONSISTENT", "INCONSISTENT", "INSUFFICIENT_EVIDENCE"]
    display_label_zh: str
    binary_label: int = Field(..., description="离线二分类主标签: 0=图文一致, 1=脱离语境失实")
    confidence: float = Field(..., ge=0.0, le=1.0)
    insufficient_evidence: bool = False
    re_retrieval_triggered: bool = False
    rewritten_queries: list[str] = Field(default_factory=list)
    verdict_summary: str
    dimensions: list[DimensionVerdict] = Field(default_factory=list)
    reasoning_steps: list[ReasoningStep] = Field(default_factory=list)
    cited_evidence_ids: list[str] = Field(default_factory=list)
    conservative_mode_note: str = ""
    latency_ms: int = 0


class WorkflowNodeTrace(BaseModel):
    node_id: str
    title: str
    status: Literal["idle", "running", "completed", "skipped", "feedback", "warning"]
    round: int = 1
    latency_ms: int = 0
    summary: str = ""


class DetectionResponse(BaseModel):
    record_id: str
    image_url: str
    caption: str
    engine_mode: str
    llm_provider: str
    display_status: str
    binary_label: int
    confidence: float
    insufficient_evidence: bool
    re_retrieval_triggered: bool
    retrieval_rounds: int
    visual_output: VisualAgentOutput
    text_output: TextAgentOutput
    retrieval_output: RetrievalAgentOutput
    arbitration_output: ArbitrationOutput
    workflow_trace: list[WorkflowNodeTrace] = Field(default_factory=list)
    latency_ms: int = 0
    created_at: str = ""


class KnowledgeArticleCreate(BaseModel):
    id: str | None = None
    title: str
    content: str
    publish_date: str = ""
    location: str = ""
    entities: list[str] = Field(default_factory=list)
    scene_tags: list[str] = Field(default_factory=list)
    source_outlet: str = "人工录入核查档案"
    source_url: str = ""
    source_image_id: str = ""
    data_split: str = "train"


class KnowledgeSearchRequest(BaseModel):
    query: str
    top_k: int = 5
    threshold: float | None = None


class SettingsUpdateRequest(BaseModel):
    llm_mode: Literal["live_mllm"] | None = None
    mllm_api_base: str | None = None
    mllm_api_key: str | None = None
    mllm_vision_model: str | None = None
    mllm_text_model: str | None = None
    rag_top_k: int | None = None
    rag_similarity_threshold: float | None = None
    agent_max_json_retries: int | None = None
