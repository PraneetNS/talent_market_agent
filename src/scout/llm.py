"""Share one model configuration so graph steps use consistent defaults."""

from random import uniform
from time import sleep as _sleep
from typing import TypeVar

from langchain_core.messages import BaseMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel

from .config import LLM_FALLBACK_MODEL, LLM_MODEL, get_required_setting


StructuredModel = TypeVar("StructuredModel", bound=BaseModel)


class StructuredOutputError(RuntimeError):
    """Let the analysis continue when structured output cannot be recovered."""


def get_llm(max_tokens: int = 4096, model: str | None = None) -> ChatGoogleGenerativeAI:
    """Share Gemini credentials and an output budget across graph steps."""
    return ChatGoogleGenerativeAI(
        model=model or LLM_MODEL,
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
    """Back off on quota errors and reserve correction messages for other failures."""
    conversation = list(messages)
    corrections = 0
    rate_waits = 0
    model = None
    while corrections <= retries:
        try:
            result = get_llm(max_tokens=max_tokens, model=model).with_structured_output(schema).invoke(conversation)
            if not isinstance(result, schema):
                raise TypeError(f"Expected {schema.__name__} output.")
            return result
        except Exception as error:
            detail = f"{type(error).__name__} {error}".casefold()
            if any(marker in detail for marker in (
                "429", "resourceexhausted", "resource_exhausted", "rate limit", "ratelimit", "quota",
            )):
                if rate_waits == 3 and LLM_FALLBACK_MODEL and model is None:
                    # The primary model stayed rate limited, so try the fallback once.
                    model = LLM_FALLBACK_MODEL
                    rate_waits = 0
                    continue
                if rate_waits == 3:
                    raise StructuredOutputError(
                        f"{schema.__name__} output failed after rate-limit retries."
                    ) from error
                _sleep(4 * 2**rate_waits + uniform(0, 0.5))
                rate_waits += 1
                continue
            if corrections == retries:
                raise StructuredOutputError(
                    f"{schema.__name__} output failed after retries."
                ) from error
            conversation.append(
                HumanMessage(f"The structured output failed: {error}\nReturn a corrected output.")
            )
            corrections += 1
    raise StructuredOutputError("No structured output attempts were made.")
