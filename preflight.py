"""Local, non-generative API preflight. Never prints credential values."""
from __future__ import annotations

import importlib.metadata as md
import os
import platform
import sys
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from groq import Groq


def main() -> None:
    load_dotenv(Path(__file__).resolve().parent / ".env")
    gemini_key = os.environ.get("GEMINI_API_KEY")
    groq_key = os.environ.get("GROQ_API_KEY")
    print(f"GEMINI_API_KEY={bool(gemini_key)}")
    print(f"GROQ_API_KEY={bool(groq_key)}")
    print(f"python={sys.version.split()[0]}")
    print(f"platform={platform.platform()}")
    for package in ("google-genai", "groq", "python-dotenv", "numpy", "pandas", "scipy", "matplotlib", "PyYAML"):
        try:
            print(f"{package}={md.version(package)}")
        except md.PackageNotFoundError:
            print(f"{package}=not-installed")

    # These list-model calls authenticate but do not generate content.
    # SDK responses do not expose HTTP headers in a stable public interface;
    # use provider account pages for exact quotas and headers if supplied.
    if gemini_key:
        try:
            client = genai.Client(api_key=gemini_key)
            print("GEMINI_MODELS_START")
            candidates = {"models/gemini-3.5-flash-lite", "models/gemini-4-hydrogen"}
            for model in client.models.list():
                name = getattr(model, "name", "")
                if name in candidates:
                    print(name)
            print("GEMINI_MODELS_END")
        except Exception as exc:
            response = getattr(exc, "response", None)
            status = getattr(response, "status_code", None) or getattr(exc, "status_code", None) or "unknown"
            print(f"GEMINI_LIST_ERROR={type(exc).__name__} HTTP_STATUS={status}")
    if groq_key:
        try:
            client = Groq(api_key=groq_key)
            print("GROQ_MODELS_START")
            deprecated = {"qwen/qwen3.6-27b", "llama-3.1-8b-instant", "llama-3.3-70b-versatile", "qwen/qwen3-32b", "meta-llama/llama-4-scout-17b-16e-instruct", "groq/compound", "groq/compound-mini"}
            for model in client.models.list().data:
                mid = model.id
                if mid not in deprecated and not any(tag in mid.lower() for tag in ("guard", "whisper", "speech", "tts", "embed", "moderation")):
                    print(mid)
            print("GROQ_MODELS_END")
        except Exception as exc:
            print(f"GROQ_LIST_ERROR={type(exc).__name__} HTTP_STATUS={getattr(getattr(exc, 'response', None), 'status_code', 'unknown')}")


if __name__ == "__main__":
    main()
