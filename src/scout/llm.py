"""Share one model configuration so graph steps use consistent defaults."""

from typing import TypeVar

from langchain_core.messages import BaseMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel

from .config import LLM_MODEL, get_required_setting


StructuredModel = TypeVar("StructuredModel", bound=BaseModel)


class StructuredOutputError(RuntimeError):
    """Let the analysis continue when structured output cannot be recovered."""


def get_llm(max_tokens: int = 4096) -> ChatGoogleGenerativeAI:
    """Share Gemini credentials and an output budget across graph steps."""
    return ChatGoogleGenerativeAI(
        model=LLM_MODEL,
        max_tokens=max_tokens,
        api_key=get_required_setting("GEMINI_API_KEY"),
        vertexai=False,
    )


def invoke_structured(
    schema: type[StructuredModel],
    messages: list[BaseMessage],
    retries: int = 2,
    *,
    max_tokens: int = 4096,
) -> StructuredModel:
    """Give Gemini validation feedback before the caller falls back to Python."""
    conversation = list(messages)
    for attempt in range(retries + 1):
        try:
            result = get_llm(max_tokens=max_tokens).with_structured_output(schema).invoke(conversation)
            if not isinstance(result, schema):
                raise TypeError(f"Expected {schema.__name__} output.")
            return result
        except Exception as error:
            if attempt == retries:
                raise StructuredOutputError(
                    f"{schema.__name__} output failed after retries."
                ) from error
            conversation.append(
                HumanMessage(f"The structured output failed: {error}\nReturn a corrected output.")
            )
    raise StructuredOutputError("No structured output attempts were made.")
