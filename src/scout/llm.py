"""Share one model configuration so graph steps use consistent defaults."""

from langchain_google_genai import ChatGoogleGenerativeAI

from .config import LLM_MODEL, get_required_setting


def get_llm(max_tokens: int = 4096) -> ChatGoogleGenerativeAI:
    """Share Gemini credentials and an output budget across graph steps."""
    return ChatGoogleGenerativeAI(
        model=LLM_MODEL,
        max_tokens=max_tokens,
        api_key=get_required_setting("GEMINI_API_KEY"),
        vertexai=False,
    )
