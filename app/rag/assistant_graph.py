
from __future__ import annotations

import re
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from app.rag.answer_generator import answer_question


FALLBACK_ANSWER = (
    "I don't know based on the available knowledge-base documents."
)


class AssistantState(TypedDict, total=False):
    question: str
    authenticated_team: str
    top_k: int
    answer: str
    citations: list[dict[str, Any]]
    retrieved_chunks: int
    error: str


def validate_input(state: AssistantState) -> AssistantState:
    """Validate inputs. Team identity must come from trusted server code."""
    question = state.get("question", "")
    team = state.get("authenticated_team")
    top_k = state.get("top_k", 5)

    if not isinstance(question, str) or not question.strip():
        return {"error": "A non-empty question is required."}

    if team not in {"hr", "finance"}:
        return {"error": "A valid authenticated team is required."}

    if not isinstance(top_k, int) or isinstance(top_k, bool) or not 1 <= top_k <= 10:
        return {"error": "top_k must be an integer between 1 and 10."}

    return {
        "question": question.strip(),
        "authenticated_team": team,
        "top_k": top_k,
    }


def generate_answer(state: AssistantState) -> AssistantState:
    """Run retrieval and answer generation."""
    if state.get("error"):
        return {}

    result = answer_question(
        state["question"],
        team=state["authenticated_team"],
        top_k=state["top_k"],
    )

    return {
        "answer": result.get("answer", ""),
        "citations": result.get("citations", []),
        "retrieved_chunks": result.get("retrieved_chunks", 0),
    }


def validate_response(state: AssistantState) -> AssistantState:
    """Validate citations against the sources returned by answer generation."""
    if state.get("error"):
        return {}

    answer = state.get("answer", "")
    citations = state.get("citations", [])

    if not isinstance(answer, str) or not answer.strip():
        return {
            "answer": FALLBACK_ANSWER,
            "citations": [],
        }

    if not isinstance(citations, list):
        return {
            "answer": FALLBACK_ANSWER,
            "citations": [],
        }

    if answer.strip() == FALLBACK_ANSWER:
        return {
            "answer": FALLBACK_ANSWER,
            "citations": [],
        }

    valid_ids = {
        item.get("source_id")
        for item in citations
        if isinstance(item, dict)
        and isinstance(item.get("source_id"), str)
    }

    # Remove invisible Unicode formatting characters.
    normalized_answer = re.sub(
        r"[\u200b-\u200f\u2060\ufeff]",
        "",
        answer,
    )

    # Accept both standard and alternate citation brackets.
    matches = re.findall(
        r"\[\s*(S\d+)\s*\]|【\s*(S\d+)\s*】",
        normalized_answer,
    )

    referenced_ids = {
        standard_id or alternate_id
        for standard_id, alternate_id in matches
    }

    if (
        not referenced_ids
        or not valid_ids
        or not referenced_ids.issubset(valid_ids)
    ):
        return {
            "answer": FALLBACK_ANSWER,
            "citations": [],
        }

    # Normalize citation formatting before returning the response.
    normalized_answer = re.sub(
        r"【\s*(S\d+)\s*】",
        r"[\1]",
        normalized_answer,
    )

    normalized_answer = re.sub(
        r"\[\s*(S\d+)\s*\]",
        r"[\1]",
        normalized_answer,
    )

    return {
        "answer": normalized_answer,
        "citations": citations,
    }


def build_assistant_graph():
    workflow = StateGraph(AssistantState)

    workflow.add_node("validate_input", validate_input)
    workflow.add_node("generate_answer", generate_answer)
    workflow.add_node("validate_response", validate_response)

    workflow.add_edge(START, "validate_input")

    workflow.add_conditional_edges(
        "validate_input",
        lambda state: "stop" if state.get("error") else "continue",
        {
            "stop": END,
            "continue": "generate_answer",
        },
    )

    workflow.add_edge("generate_answer", "validate_response")
    workflow.add_edge("validate_response", END)

    return workflow.compile()


assistant_graph = build_assistant_graph()


def ask_with_graph(
    question: str,
    authenticated_team: str,
    top_k: int = 5,
) -> dict[str, Any]:
    """Invoke the graph using a trusted authenticated team identity."""
    result = assistant_graph.invoke(
        {
            "question": question,
            "authenticated_team": authenticated_team,
            "top_k": top_k,
        }
    )

    if result.get("error"):
        return {
            "error": result["error"],
            "answer": None,
            "citations": [],
            "retrieved_chunks": 0,
        }

    return {
        "answer": result.get("answer", FALLBACK_ANSWER),
        "citations": result.get("citations", []),
        "retrieved_chunks": result.get("retrieved_chunks", 0),
    }
