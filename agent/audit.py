"""Audit log (plan §4.8): one JSON line per memo and per chat answer, appended to data/cache/audit/audit_log.jsonl.

Fields follow the plan: user, timestamp, ticker, data as-of dates, model versions, tool calls, memo hash,
chat turns, refusals. The format is PROVISIONAL until agreed with Member 4 (governance).
Append-only: nothing in the app edits or deletes earlier lines.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

AUDIT_FORMAT = "audit_v1"


def log_event(event: str, **fields) -> dict:
    """Append one record. event: "memo" | "chat_turn" | "chat_start"."""
    rec = {"format": AUDIT_FORMAT, "event": event,
           "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"), **fields}
    config.AUDIT_LOG.parent.mkdir(parents=True, exist_ok=True)
    with config.AUDIT_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    return rec


def read_log(event: str | None = None, ticker: str | None = None) -> list[dict]:
    if not config.AUDIT_LOG.exists():
        return []
    out = []
    for line in config.AUDIT_LOG.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if (event is None or rec.get("event") == event) and (ticker is None or rec.get("ticker") == ticker):
            out.append(rec)
    return out
