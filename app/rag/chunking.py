from __future__ import annotations

import re
from typing import Any

from app.rag.document_loader import SourceDocument


HEADING_RE = re.compile(r"^(#{2,3})\s+(.+?)\s*$", re.MULTILINE)


def section_chunks(document: SourceDocument) -> list[dict[str, Any]]:
    """
    Split on Markdown ## and ### headings.
    A ### subsection belongs to its nearest preceding ## chapter.
    Text before the first heading is retained as an Introduction section.
    """
    body = document.body
    matches = list(HEADING_RE.finditer(body))
    common = {
        key: value.isoformat() if hasattr(value, "isoformat") else value
        for key, value in document.metadata.items()
    }

    if not matches:
        return [{
            "text": body,
            "metadata": {**common, "source_file": document.path,
                         "section": "Document", "chapter": None,
                         "heading_level": 0, "chunk_index": 0}
        }]

    chunks: list[dict[str, Any]] = []
    first_start = matches[0].start()
    prefix = body[:first_start].strip()
    if prefix:
        chunks.append({
            "text": prefix,
            "metadata": {**common, "source_file": document.path,
                         "section": "Introduction", "chapter": None,
                         "heading_level": 0, "chunk_index": len(chunks)}
        })

    current_chapter = None
    for index, match in enumerate(matches):
        level = len(match.group(1))
        heading = match.group(2).strip()
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(body)
        text = body[start:end].strip()
        if level == 2:
            current_chapter = heading
        if not text:
            continue
        chunks.append({
            "text": f"{heading}\n{text}",
            "metadata": {
                **common,
                "source_file": document.path,
                "section": heading,
                "chapter": current_chapter if level == 3 else None,
                "heading_level": level,
                "chunk_index": len(chunks),
            }
        })
    return chunks
