import os
from pathlib import Path
from typing import Generator, Optional

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from .config import settings


PROJECT_ROOT = Path(__file__).resolve().parents[3]
load_dotenv(PROJECT_ROOT / ".env")


def _normalize_db_url(raw_url: str) -> str:
    if raw_url.startswith("sqlite:///"):
        path_str = raw_url.replace("sqlite:///", "", 1)
        db_path = Path(path_str)
        if db_path.parent:
            db_path.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{db_path.resolve()}"
    return raw_url


def _build_database_url_from_shared_env() -> Optional[str]:
    if os.getenv("STORE_DB_URL"):
        return None

    db_type = os.getenv("DB_TYPE")
    if not db_type:
        return None

    db_type = db_type.lower()

    if db_type == "mysql":
        host = os.getenv("DB_HOST", "localhost")
        port = os.getenv("DB_PORT", "3306")
        user = os.getenv("DB_USER", "root")
        password = os.getenv("DB_PASSWORD", "")

        store_db_name = os.getenv("STORE_DB_NAME", "openjiuwen_market")

        return (
            f"mysql+pymysql://{user}:{password}@"
            f"{host}:{port}/{store_db_name}?charset=utf8mb4"
        )

    return None


def _get_effective_database_url() -> str:
    shared_url = _build_database_url_from_shared_env()
    if shared_url:
        return _normalize_db_url(shared_url)

    return _normalize_db_url(settings.db_url)


DATABASE_URL = _get_effective_database_url()

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False} if DATABASE_URL.startswith("sqlite:///") else {},
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db() -> Generator:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
