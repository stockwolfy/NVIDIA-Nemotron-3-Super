"""
Unit tests for the resilience module (ResilientClient, estimate_cost).
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from resilience import ResilientClient, estimate_cost


# ---------------------------------------------------------------------------
# estimate_cost tests
# ---------------------------------------------------------------------------

def test_estimate_cost_zero():
    """Zero tokens should produce zero cost."""
    assert estimate_cost(0, 0) == 0.0


def test_estimate_cost_basic():
    """Known token counts should produce expected cost.

    nemotron pricing: input=$0.0015/1K, output=$0.006/1K
    1000 input + 1000 output = 0.0015 + 0.006 = 0.0075
    """
    cost = estimate_cost(1000, 1000)
    assert abs(cost - 0.0075) < 1e-9


def test_estimate_cost_large():
    """Large token counts should scale proportionally.

    10000 input + 5000 output = 0.015 + 0.03 = 0.045
    """
    cost = estimate_cost(10000, 5000)
    assert abs(cost - 0.045) < 1e-9


# ---------------------------------------------------------------------------
# ResilientClient tests
# ---------------------------------------------------------------------------

def test_resilient_client_init():
    """Can create a ResilientClient with mock parameters."""
    client = ResilientClient(
        base_url="https://example.com/v1",
        api_key="test-key-12345",
    )
    assert client.max_retries == 3
    assert client.base_delay == 1.0
    assert client.client is not None


def test_retry_count_default():
    """Default max_retries should be 3."""
    client = ResilientClient(
        base_url="https://example.com/v1",
        api_key="test-key-12345",
    )
    assert client.max_retries == 3
