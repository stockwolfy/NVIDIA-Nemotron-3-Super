"""Shared NVIDIA NIM API client configuration."""

import os

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from openai import OpenAI

NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
MODEL = "private/nvidia/nemotron-3-super-120b-a12b"
NVIDIA_API_KEY = os.environ.get("NVIDIA_API_KEY", "")


def get_client(api_key: str = "", base_url: str = "") -> OpenAI:
    """Create an OpenAI client configured for NVIDIA NIM."""
    return OpenAI(
        base_url=base_url or NVIDIA_BASE_URL,
        api_key=api_key or NVIDIA_API_KEY,
        default_headers={"NVCF-POLL-SECONDS": "1800"},
    )
