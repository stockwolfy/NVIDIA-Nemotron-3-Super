"""Shared NVIDIA NIM API client configuration."""

import os

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from openai import OpenAI

NVIDIA_BASE_URL = "http://127.0.0.1:8123/v1"
MODEL = "0f974885d5045d79ad56d539c5f8ee6cba2a1513"
NVIDIA_API_KEY = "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"


def get_client(api_key: str = "", base_url: str = "") -> OpenAI:
    """Create an OpenAI client configured for NVIDIA NIM."""
    return OpenAI(
        base_url=base_url or NVIDIA_BASE_URL,
        api_key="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",
        default_headers={"NVCF-POLL-SECONDS": "1800"},
    )
