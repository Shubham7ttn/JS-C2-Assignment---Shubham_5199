from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Header, HTTPException, status
from pydantic import BaseModel, Field

from app.rag.assistant_graph import ask_with_graph
from app.security.audit import write_audit_event
from app.security.auth import authenticate_api_key

app = FastAPI(
    title="Secure Knowledge Assistant API",
    version="1.0.0",
    description="Team-authenticated RAG assistant with citation validation.",
)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=10)


class AskResponse(BaseModel):
    answer: str | None
    citations: list[dict[str, Any]]
    retrieved_chunks: int


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(
    payload: AskRequest,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> AskResponse:
    # The team is derived exclusively from the server-side API-key mapping.
    try:
        team = authenticate_api_key(x_api_key)
    except HTTPException:
        write_audit_event(
            team="unknown",
            tool="ask",
            query=payload.question,
            outcome="unauthorized",
        )
        raise

    try:
        result = ask_with_graph(
            question=payload.question,
            authenticated_team=team,
            top_k=payload.top_k,
        )
        if result.get("error"):
            write_audit_event(
                team=team,
                tool="ask",
                query=payload.question,
                outcome="validation_error",
            )
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="The request could not be processed.",
            )

        write_audit_event(
            team=team,
            tool="ask",
            query=payload.question,
            outcome="success",
        )
        return AskResponse(
            answer=result.get("answer"),
            citations=result.get("citations", []),
            retrieved_chunks=result.get("retrieved_chunks", 0),
        )
    except HTTPException:
        raise
    except Exception:
        write_audit_event(
            team=team,
            tool="ask",
            query=payload.question,
            outcome="error",
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An internal error occurred while processing the request.",
        ) from None
