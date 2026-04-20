"""Cache initialization (no-op for OpenAI backend)."""

from __future__ import annotations

def ensure_cache() -> None:
    """Preserved API for compatibility with AgentSkillOS builder."""
    return None
