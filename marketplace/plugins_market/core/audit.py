import logging
import random
import string
import time
from datetime import datetime
from typing import Any, Dict, Optional

from sqlalchemy.orm import Session

from plugins_market.core.context import get_request_id, get_duration_ms, _BJ_TZ
from plugins_market.models.base import Base
from sqlalchemy import Column, String, Integer, Text, JSON, DateTime, Index
from sqlalchemy.dialects.mysql import BIGINT

logger = logging.getLogger(__name__)


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id = Column(BIGINT(unsigned=True), primary_key=True, autoincrement=True)
    request_id = Column(String(64), nullable=False, index=True)
    event_id = Column(String(64), unique=True, nullable=False, index=True)

    event_type = Column(String(50), nullable=False)
    action = Column(String(20), nullable=False)

    operator_id = Column(String(64), nullable=False, index=True)
    operator_name = Column(String(100), nullable=True)

    resource_type = Column(String(30), nullable=False)
    resource_id = Column(String(100), nullable=True, index=True)
    resource_version = Column(String(30), nullable=True)

    result = Column(String(20), nullable=False)
    duration_ms = Column(Integer, nullable=False)
    detail = Column(Text, nullable=True)

    ip_address = Column(String(45), nullable=True)
    user_agent = Column(String(255), nullable=True)

    extra = Column(JSON, nullable=True)
    created_at = Column(DateTime(3), nullable=False)

    __table_args__ = (
        Index("idx_event_type_action", event_type, action),
    )


class AuditService:
    
    @staticmethod
    def create_event_id() -> str:
        now_ms = int(time.time() * 1000)
        rand_chars = "".join(random.choices(string.ascii_lowercase + string.digits, k=6))
        return f"audit_{now_ms}_{rand_chars}"
    
    @staticmethod
    def log(
        db: Session,
        event_type: str,
        action: str,
        operator_id: str,
        operator_name: Optional[str] = None,
        resource_type: str = "",
        resource_id: Optional[str] = None,
        resource_version: Optional[str] = None,
        result: str = "SUCCESS",
        detail: Optional[str] = None,
        ip_address: Optional[str] = None,
        user_agent: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Record an audit log entry.
        Only mutation operations should call this (PUBLISH, IMPORT, DELETE).
        Query and auth operations are intentionally not audited.
        """
        try:
            request_id = get_request_id() or "unknown"
            duration_ms = get_duration_ms()
            event_id = AuditService.create_event_id()
            
            audit_entry = AuditLog(
                request_id=request_id,
                event_id=event_id,
                event_type=event_type,
                action=action,
                operator_id=operator_id,
                operator_name=operator_name,
                resource_type=resource_type,
                resource_id=resource_id,
                resource_version=resource_version,
                result=result,
                duration_ms=duration_ms,
                detail=detail,
                ip_address=ip_address,
                user_agent=user_agent,
                extra=extra or {},
                created_at=datetime.now(_BJ_TZ),
            )
            
            db.add(audit_entry)
            db.commit()
            
            # Also log to structured logger
            logger.info(
                f"Audit: {event_type}.{action}",
                extra={
                    "request_id": request_id,
                    "event_id": event_id,
                    "event_type": event_type,
                    "action": action,
                    "operator_id": operator_id,
                    "operator_name": operator_name,
                    "resource_type": resource_type,
                    "resource_id": resource_id,
                    "result": result,
                    "duration_ms": duration_ms,
                    "detail": detail,
                },
            )
            
        except Exception as e:
            logger.error(f"Failed to write audit log: {e}", exc_info=True)
            # Try to rollback
            try:
                db.rollback()
            except:
                pass


# Convenience function
def audit_log(
    db: Session,
    event_type: str,
    action: str,
    operator_id: str,
    **kwargs
) -> None:
    """Simple wrapper for AuditService.log"""
    AuditService.log(db, event_type, action, operator_id, **kwargs)
