from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.schemas import (
    ArbitrationOutput,
    RetrievalAgentOutput,
    TextAgentOutput,
    VisualAgentOutput,
    WorkflowNodeTrace,
)


@dataclass
class SharedContext:
    """Shared execution context passed sequentially across the 4 specialized Agents."""

    record_id: str
    image_path: Path | None
    image_url: str
    caption: str
    engine_mode: str = "multi_agent"
    use_rag: bool = True
    enable_feedback: bool = True
    enable_web_search: bool = False
    visual_override: dict[str, Any] | None = None
    similarity_threshold: float | None = None

    visual_output: VisualAgentOutput | None = None
    text_output: TextAgentOutput | None = None
    retrieval_output: RetrievalAgentOutput | None = None
    arbitration_output: ArbitrationOutput | None = None
    rewritten_queries: list[str] = field(default_factory=list)
    targeted_visual_check: dict[str, Any] | None = None
    workflow_trace: list[WorkflowNodeTrace] = field(default_factory=list)
