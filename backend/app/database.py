from __future__ import annotations

import logging
from typing import Generator

from sqlalchemy import create_engine, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import settings

logger = logging.getLogger(__name__)


class Base(DeclarativeBase):
    pass


def _create_db_engine():
    """Prefer MySQL 8.0 as designed in the thesis; gracefully fall back to SQLite if MySQL is offline."""
    primary_url = settings.database_url
    try:
        if "mysql" in primary_url:
            connect_args = {"connect_timeout": 3}
        elif "sqlite" in primary_url:
            connect_args = {"check_same_thread": False}
        else:
            connect_args = {}
        eng = create_engine(
            primary_url,
            pool_pre_ping=True,
            pool_recycle=1800,
            connect_args=connect_args,
        )
        with eng.connect() as conn:
            conn.execute(text("SELECT 1"))
        backend_name = "sqlite" if "sqlite" in primary_url else "mysql"
        logger.info("Connected to primary database (%s): %s", backend_name, primary_url.split("@")[-1])
        return eng, backend_name
    except Exception as exc:
        logger.warning("Primary MySQL unavailable (%s). Falling back to SQLite.", exc)
        fallback = create_engine(
            settings.sqlite_fallback_url,
            connect_args={"check_same_thread": False},
        )
        return fallback, "sqlite"


engine, active_db_backend = _create_db_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db() -> None:
    import app.models  # noqa: F401

    Base.metadata.create_all(bind=engine)


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
