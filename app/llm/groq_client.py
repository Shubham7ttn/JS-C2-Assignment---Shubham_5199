"""Groq LLM client for the Secure Knowledge Assistant.

Loads credentials from the project-root .env file. Never hard-code API keys here.
"""

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from groq import Groq


# app/llm/groq_client.py -> project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"

# Load the project configuration even when this module is imported from another
# working directory (for example, when running the API from a different folder).
load_dotenv(dotenv_path=ENV_FILE)


def get_model_name() -> str:
    """Return the configured Groq model name."""
    model = os.getenv("GROQ_MODEL")
    if not model:
        raise RuntimeError(
            f"GROQ_MODEL is missing. Add it to the project .env file: {ENV_FILE}"
        )
    return model


def get_groq_client() -> Groq:
    """Create an authenticated Groq client using the environment variable."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            f"GROQ_API_KEY is missing. Check the project .env file: {ENV_FILE}"
        )
    return Groq(api_key=api_key)


def generate_completion(
    messages: list[dict[str, Any]],
    *,
    max_completion_tokens: int = 1024,
) -> str:
    """Generate a chat completion and return the assistant's text."""
    if not messages:
        raise ValueError("messages must contain at least one message")

    client = get_groq_client()
    completion = client.chat.completions.create(
        model=get_model_name(),
        messages=messages,
        max_completion_tokens=max_completion_tokens,
    )

    answer = completion.choices[0].message.content
    return answer or ""
