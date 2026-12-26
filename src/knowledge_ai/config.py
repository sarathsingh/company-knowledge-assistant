"""Settings come from environment variables or a private .env file."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# US dollars per million tokens: (input, output). OpenAI list prices, December 2026.
PRICES = {
    "gpt-6-luna": (0.10, 0.50),
    "gpt-5.6-terra": (2.00, 12.00),
    "text-embedding-3-small": (0.02, 0.0),
}


@dataclass(frozen=True)
class Settings:
    base_url: str | None
    api_key: str
    fast_model: str
    strong_model: str
    embedding_model: str


def load_settings() -> Settings:
    load_dotenv(Path.cwd() / ".env")
    load_dotenv(Path.home() / ".ai-portfolio" / ".env")
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set. Copy .env.example to .env and fill it in.")
    return Settings(
        base_url=os.getenv("OPENAI_BASE_URL") or None,
        api_key=api_key,
        fast_model=os.getenv("MODEL_FAST", "gpt-6-luna"),
        strong_model=os.getenv("MODEL_STRONG", "gpt-5.6-terra"),
        embedding_model=os.getenv("MODEL_EMBEDDING", "text-embedding-3-small"),
    )


def make_client(settings: Settings):
    """Uses Langfuse's traced client when its keys are set, otherwise the plain one."""
    if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
        from langfuse.openai import OpenAI
    else:
        from openai import OpenAI
    return OpenAI(base_url=settings.base_url, api_key=settings.api_key, timeout=90, max_retries=6)


def cost_usd(model: str, input_tokens: int, output_tokens: int = 0) -> float:
    price_in, price_out = PRICES.get(model, (0.0, 0.0))
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000
