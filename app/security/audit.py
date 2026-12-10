from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_LOCK = threading.Lock()


def write_audit_event(
    *,
    team: str,
    tool: str,
    query: str,
    outcome: str,
) -> None:
    """Append a minimal audit event. Never pass API keys or retrieved document text here."""
    log_path = Path(os.getenv("AUDIT_LOG_PATH", "storage/audit.jsonl"))
    log_path.parent.mkdir(parents=True, exist_ok=True)

    event: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "team": team,
        "tool": tool,
        "query": query,
        "outcome": outcome,
    }

    with _LOCK:
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")
