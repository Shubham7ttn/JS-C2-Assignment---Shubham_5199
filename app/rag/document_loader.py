from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
import re
from typing import Any

import yaml


FRONT_MATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n?(.*)\Z", re.DOTALL)


@dataclass
class SourceDocument:
    path: str
    body: str
    metadata: dict[str, Any]


def load_markdown(path: Path) -> SourceDocument:
    """Load one Markdown file and parse its YAML front matter."""
    raw = path.read_text(encoding="utf-8")
    match = FRONT_MATTER_RE.match(raw)
    if not match:
        raise ValueError(f"Missing or invalid YAML front matter: {path.name}")

    metadata = yaml.safe_load(match.group(1)) or {}
    if not isinstance(metadata, dict):
        raise ValueError(f"Front matter must be a YAML mapping: {path.name}")

    required = ("title", "doc_id", "team", "date", "version")
    missing = [key for key in required if not metadata.get(key)]
    if missing:
        raise ValueError(f"{path.name} missing required metadata: {', '.join(missing)}")

    if metadata["team"] not in {"hr", "finance", "all"}:
        raise ValueError(f"Unsupported team '{metadata['team']}' in {path.name}")

    try:
        metadata["date"] = date.fromisoformat(str(metadata["date"]))
    except ValueError as exc:
        raise ValueError(f"Invalid ISO date in {path.name}") from exc

    metadata["version"] = str(metadata["version"])
    return SourceDocument(path=path.name, body=match.group(2).strip(), metadata=metadata)


def load_all_documents(directory: Path) -> list[SourceDocument]:
    paths = sorted(directory.glob("*.md"))
    if not paths:
        raise FileNotFoundError(f"No Markdown documents found in {directory}")
    return [load_markdown(path) for path in paths]
