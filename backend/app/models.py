from __future__ import annotations

from datetime import datetime
from sqlalchemy import Boolean, DateTime, Float, Integer, JSON, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


class DetectionRecord(Base):
    __tablename__ = "detection_records"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    image_path: Mapped[str] = mapped_column(String(512), nullable=False)
    image_hash: Mapped[str] = mapped_column(String(64), default="")
    caption: Mapped[str] = mapped_column(Text, nullable=False)
    engine_mode: Mapped[str] = mapped_column(String(32), default="multi_agent")
    llm_provider: Mapped[str] = mapped_column(String(32), default="local_engine")
    display_status: Mapped[str] = mapped_column(String(32), nullable=False)
    binary_label: Mapped[int] = mapped_column(Integer, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    insufficient_evidence: Mapped[bool] = mapped_column(Boolean, default=False)
    re_retrieval_triggered: Mapped[bool] = mapped_column(Boolean, default=False)
    retrieval_rounds: Mapped[int] = mapped_column(Integer, default=1)
    visual_output: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    text_output: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    retrieval_output: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    arbitration_output: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    evidence_summary: Mapped[str] = mapped_column(Text, default="")
    latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class KnowledgeArticle(Base):
    __tablename__ = "knowledge_articles"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    source_dataset: Mapped[str] = mapped_column(String(64), default="VisualNews_Train")
    source_image_id: Mapped[str] = mapped_column(String(128), default="")
    data_split: Mapped[str] = mapped_column(String(32), default="train")
    title: Mapped[str] = mapped_column(String(512), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    publish_date: Mapped[str] = mapped_column(String(32), default="")
    location: Mapped[str] = mapped_column(String(128), default="")
    entities: Mapped[list | None] = mapped_column(JSON, nullable=True)
    scene_tags: Mapped[list | None] = mapped_column(JSON, nullable=True)
    source_outlet: Mapped[str] = mapped_column(String(128), default="")
    source_url: Mapped[str] = mapped_column(String(512), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class BenchmarkRun(Base):
    __tablename__ = "benchmark_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    run_name: Mapped[str] = mapped_column(String(128), nullable=False)
    dataset_name: Mapped[str] = mapped_column(String(128), default="NewsCLIPpings_Merged_Balanced_Mini")
    sample_count: Mapped[int] = mapped_column(Integer, default=0)
    similarity_threshold: Mapped[float] = mapped_column(Float, default=0.24)
    anti_leakage_verified: Mapped[bool] = mapped_column(Boolean, default=True)
    metrics_json: Mapped[dict] = mapped_column(JSON, nullable=False)
    case_studies_json: Mapped[list | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class SystemSetting(Base):
    __tablename__ = "system_settings"

    setting_key: Mapped[str] = mapped_column(String(64), primary_key=True)
    setting_value: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, onupdate=datetime.utcnow
    )
