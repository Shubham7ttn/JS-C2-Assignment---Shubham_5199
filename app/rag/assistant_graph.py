from __future__ import annotations

from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from app.rag.answer_generator import answer_question


class AssistantState(TypedDict, total=False):
    question: str
    authenticated_team: str
    top_k: int
    answer: str
    citations: list[dict[str, Any]]
    retrieved_chunks: int
    error: str


def validate_input(state: AssistantState) -> AssistantState:
    """Validate inputs. authenticated_team must be supplied by trusted server code."""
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
    """Run the existing retrieval + LLM answer generator."""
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
    """Fail closed if the answer or its citations are malformed."""
    if state.get("error"):
        return {}

    answer = state.get("answer", "")
    citations = state.get("citations", [])

    if not isinstance(answer, str) or not answer.strip():
        return {
            "answer": "I don't know based on the available knowledge-base documents.",
            "citations": [],
        }

    if not isinstance(citations, list):
        return {
            "answer": "I don't know based on the available knowledge-base documents.",
            "citations": [],
        }

    valid_ids = {
        item.get("source_id")
        for item in citations
        if isinstance(item, dict) and isinstance(item.get("source_id"), str)
    }

    # Every bracketed source reference in the answer must exist in the citations.
    import re

    referenced_ids = set(re.findall(r"\[(S\d+)\]", answer))
    if referenced_ids and not referenced_ids.issubset(valid_ids):
        return {
            "answer": "I don't know based on the available knowledge-base documents.",
            "citations": [],
        }

    if answer.strip() != "I don't know based on the available knowledge-base documents.":
        if not referenced_ids or not citations:
            return {
                "answer": "I don't know based on the available knowledge-base documents.",
                "citations": [],
            }

    return {}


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
    """Invoke the graph using a team identity established by trusted server code."""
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
        "answer": result.get("answer", ""),
        "citations": result.get("citations", []),
        "retrieved_chunks": result.get("retrieved_chunks", 0),
    }
