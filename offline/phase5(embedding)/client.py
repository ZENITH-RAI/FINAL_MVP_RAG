"""
Secure Google Gemini Client Factory for Day 4 Embedding Module.
"""

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from google import genai


def get_gemini_client(api_key: Optional[str] = None) -> genai.Client:
    """
    Initializes and returns a Google GenAI Client using the configured API key.

    Security & Isolation:
    - Never prints or logs the API key.
    - Loads from explicit parameter or GEMINI_API_KEY in environment / .env.
    - Raises ValueError with clear instructions if key is absent.
    """
    # Proactively load .env from workspace root if not already set
    if not os.environ.get("GEMINI_API_KEY"):
        workspace_dir = Path(__file__).resolve().parent.parent
        env_file = workspace_dir / ".env"
        if env_file.exists():
            load_dotenv(dotenv_path=env_file)
        else:
            load_dotenv()

    resolved_key = api_key or os.environ.get("GEMINI_API_KEY")

    if not resolved_key or not resolved_key.strip():
        raise ValueError(
            "GEMINI_API_KEY is not set. Please set the GEMINI_API_KEY environment variable "
            "or provide it in your .env file."
        )

    return genai.Client(api_key=resolved_key)
