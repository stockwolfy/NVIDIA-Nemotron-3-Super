"""
Retry and resilience layer for Nemotron 3 Super API calls.

Provides exponential backoff with jitter, cost estimation,
and rate limit detection. Uses only standard library + openai.
"""

import sys
import time
import random
import logging

import openai

logger = logging.getLogger(__name__)
handler = logging.StreamHandler(sys.stderr)
handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
logger.addHandler(handler)
logger.setLevel(logging.INFO)

# NIM pricing for Nemotron (USD per 1K tokens)
PRICING = {
    "nemotron": {"input": 0.0015, "output": 0.006},
}

RETRYABLE_EXCEPTIONS = (
    openai.RateLimitError,
    openai.APITimeoutError,
    openai.APIConnectionError,
    openai.InternalServerError,
)


class ResilientClient:
    """Wraps an OpenAI client with retry logic and exponential backoff."""

    def __init__(self, base_url: str, api_key: str, max_retries: int = 3, timeout: int = 1800):
        self.client = openai.OpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=timeout,
            max_retries=0,  # We handle retries ourselves
        )
        self.max_retries = max_retries
        self.base_delay = 1.0  # seconds

    def chat_completions_create(self, **kwargs):
        """Wraps client.chat.completions.create() with retry logic.

        Uses exponential backoff with jitter: 1s, 2s, 4s, 8s...
        Retries on RateLimitError, APITimeoutError, APIConnectionError,
        and InternalServerError.
        """
        last_exception = None

        for attempt in range(self.max_retries + 1):
            try:
                return self.client.chat.completions.create(**kwargs)
            except RETRYABLE_EXCEPTIONS as exc:
                last_exception = exc
                if attempt == self.max_retries:
                    logger.error("All %d retries exhausted. Last error: %s", self.max_retries, exc)
                    raise

                delay = self.base_delay * (2 ** attempt)
                jitter = random.uniform(0, delay * 0.5)
                wait = delay + jitter

                logger.warning(
                    "Attempt %d/%d failed (%s: %s). Retrying in %.1fs...",
                    attempt + 1,
                    self.max_retries + 1,
                    type(exc).__name__,
                    str(exc)[:120],
                    wait,
                )
                time.sleep(wait)

        raise last_exception  # Should not reach here, but just in case


def resilient_client(base_url: str, api_key: str, max_retries: int = 3, timeout: int = 1800) -> ResilientClient:
    """Factory function that returns a ResilientClient instance.

    Args:
        base_url: API base URL.
        api_key: API key for authentication.
        max_retries: Number of retry attempts (default: 3).
        timeout: Request timeout in seconds (default: 1800).

    Returns:
        A ResilientClient wrapping the OpenAI client.
    """
    return ResilientClient(base_url=base_url, api_key=api_key, max_retries=max_retries, timeout=timeout)


def estimate_cost(input_tokens: int, output_tokens: int, model: str = "nemotron") -> float:
    """Estimate the USD cost for a given number of tokens.

    Args:
        input_tokens: Number of input (prompt) tokens.
        output_tokens: Number of output (completion) tokens.
        model: Pricing tier key (default: "nemotron").

    Returns:
        Estimated cost in USD.
    """
    pricing = PRICING.get(model, PRICING["nemotron"])
    input_cost = (input_tokens / 1000.0) * pricing["input"]
    output_cost = (output_tokens / 1000.0) * pricing["output"]
    return input_cost + output_cost


def detect_rate_limit(response_headers: dict) -> float:
    """Check response headers for rate limit info and return wait time.

    Looks for standard rate-limit headers:
    - Retry-After
    - X-RateLimit-Reset
    - X-RateLimit-Remaining

    Args:
        response_headers: Dictionary of HTTP response headers.

    Returns:
        Suggested wait time in seconds, or 0.0 if no rate limiting detected.
    """
    if not response_headers:
        return 0.0

    # Check Retry-After header (seconds or HTTP-date)
    retry_after = response_headers.get("Retry-After") or response_headers.get("retry-after")
    if retry_after is not None:
        try:
            return float(retry_after)
        except (ValueError, TypeError):
            pass

    # Check X-RateLimit-Remaining
    remaining = response_headers.get("X-RateLimit-Remaining") or response_headers.get("x-ratelimit-remaining")
    if remaining is not None:
        try:
            if int(remaining) == 0:
                # Check reset time
                reset = response_headers.get("X-RateLimit-Reset") or response_headers.get("x-ratelimit-reset")
                if reset is not None:
                    reset_time = float(reset)
                    # If reset_time looks like a unix timestamp
                    if reset_time > 1_000_000_000:
                        wait = reset_time - time.time()
                        return max(wait, 1.0)
                    else:
                        return max(reset_time, 1.0)
                return 1.0  # Default wait when remaining is 0
        except (ValueError, TypeError):
            pass

    return 0.0
