from __future__ import annotations

import os
from typing import Any

from mcp.server.fastmcp import FastMCP

from app.rag.vector_store import load_chunks, search_chunks
from app.security.audit import write_audit_event


mcp = FastMCP("Secure Knowledge Assistant")

NOT_FOUND = "I don't know based on the available knowledge-base documents."


def get_configured_team() -> str:
    """Read the trusted team identity configured for this MCP server process."""
    team = os.getenv("MCP_TEAM", "").strip().lower()

    if team not in {"hr", "finance"}:
        raise RuntimeError(
            "MCP_TEAM must be configured as either 'hr' or 'finance'."
        )

    return team


def is_authorized(metadata: dict[str, Any], team: str) -> bool:
    return metadata.get("team") in {"all", team}


@mcp.tool()
def search_knowledge(query: str, top_k: int = 5) -> dict[str, Any]:
    """Search knowledge-base documents available to this team's MCP server."""
    team = get_configured_team()

    if not query or not query.strip():
        write_audit_event(
            team=team, tool="search_knowledge",
            query="", outcome="validation_error"
        )
        return {"error": "Query must not be empty.", "results": []}

    if not 1 <= top_k <= 10:
        write_audit_event(
            team=team, tool="search_knowledge",
            query=query[:500], outcome="validation_error"
        )
        return {"error": "top_k must be between 1 and 10.", "results": []}

    try:
        matches = search_chunks(query=query.strip(), team=team, top_k=top_k)

        results = []
        for index, item in enumerate(matches, start=1):
            metadata = item.get("metadata", {})

            # Defense in depth: never return another team's content.
            if not is_authorized(metadata, team):
                continue

            results.append({
                "source_id": f"S{index}",
                "text": item.get("text", ""),
                "title": metadata.get("title"),
                "doc_id": metadata.get("doc_id"),
                "section": metadata.get("section"),
                "version": metadata.get("version"),
                "team": metadata.get("team"),
            })

        outcome = "success" if results else "no_results"
        write_audit_event(
            team=team, tool="search_knowledge",
            query=query[:500], outcome=outcome
        )
        return {"results": results}

    except Exception:
        write_audit_event(
            team=team, tool="search_knowledge",
            query=query[:500], outcome="error"
        )
        raise


@mcp.tool()
def get_document_section(doc_id: str, section: str) -> dict[str, Any]:
    """Retrieve a specific section only if its document is authorized for this team."""
    team = get_configured_team()
    audit_query = f"doc_id={doc_id}; section={section}"

    try:
        chunks = load_chunks()

        matches = [
            item for item in chunks
            if item.get("metadata", {}).get("doc_id") == doc_id
            and item.get("metadata", {}).get("section") == section
            and is_authorized(item.get("metadata", {}), team)
        ]

        if not matches:
            write_audit_event(
                team=team, tool="get_document_section",
                query=audit_query[:500], outcome="not_found"
            )
            # Identical response for missing and inaccessible documents.
            return {"message": NOT_FOUND}

        matches.sort(
            key=lambda item: item.get("metadata", {}).get("chunk_index", 0)
        )

        write_audit_event(
            team=team, tool="get_document_section",
            query=audit_query[:500], outcome="success"
        )

        return {
            "doc_id": doc_id,
            "section": section,
            "title": matches[0]["metadata"].get("title"),
            "version": matches[0]["metadata"].get("version"),
            "content": "\n\n".join(item.get("text", "") for item in matches),
        }

    except Exception:
        write_audit_event(
            team=team, tool="get_document_section",
            query=audit_query[:500], outcome="error"
        )
        raise


@mcp.tool()
def list_sources() -> dict[str, Any]:
    """List document metadata available to this team's MCP server."""
    team = get_configured_team()

    try:
        chunks = load_chunks()
        sources: dict[tuple[str, str], dict[str, Any]] = {}

        for item in chunks:
            metadata = item.get("metadata", {})

            if not is_authorized(metadata, team):
                continue

            doc_id = metadata.get("doc_id")
            version = metadata.get("version")

            if not doc_id:
                continue

            key = (doc_id, str(version or ""))

            sources[key] = {
                "doc_id": doc_id,
                "title": metadata.get("title"),
                "team": metadata.get("team"),
                "version": version,
                "date": metadata.get("date"),
                "source_file": metadata.get("source_file"),
            }

        result = sorted(
            sources.values(),
            key=lambda source: (
                source.get("team", ""),
                source.get("title") or "",
            ),
        )

        write_audit_event(
            team=team, tool="list_sources",
            query="list authorized sources", outcome="success"
        )
        return {"sources": result, "count": len(result)}

    except Exception:
        write_audit_event(
            team=team, tool="list_sources",
            query="list authorized sources", outcome="error"
        )
        raise


if __name__ == "__main__":
    get_configured_team()
    mcp.run(transport="stdio")
