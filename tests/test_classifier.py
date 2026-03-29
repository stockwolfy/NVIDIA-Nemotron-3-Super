"""
Unit tests for the adaptive router classifier (classify_query).
"""

import os
import sys

import pytest

# Make the adaptive-router package importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'adaptive-router'))

from app import classify_query


# ---------------------------------------------------------------------------
# Simple Fact queries
# ---------------------------------------------------------------------------

def test_simple_fact_what_is():
    category, *_ = classify_query("What is the capital of France?")
    assert category == "Simple Fact"


def test_simple_fact_define():
    category, *_ = classify_query("Define photosynthesis")
    assert category == "Simple Fact"


# ---------------------------------------------------------------------------
# Moderate queries
# ---------------------------------------------------------------------------

def test_moderate_explain():
    category, *_ = classify_query("Explain the difference between TCP and UDP")
    assert category == "Moderate"


def test_moderate_compare():
    category, *_ = classify_query("Compare democracy and authoritarianism")
    assert category == "Moderate"


def test_moderate_summary():
    category, *_ = classify_query("Summarize the French Revolution")
    assert category == "Moderate"


# ---------------------------------------------------------------------------
# Multi-step queries
# ---------------------------------------------------------------------------

def test_multistep_word_problem():
    category, *_ = classify_query(
        "A train travels 60 km/h for 2 hours, then 80 km/h for 1.5 hours. "
        "What is the total distance?"
    )
    assert category == "Multi-Step"


def test_multistep_calculate():
    category, *_ = classify_query(
        "Calculate the compound interest on $10,000 at 5% for 3 years"
    )
    assert category == "Multi-Step"


def test_multistep_multiple_questions():
    category, *_ = classify_query(
        "What is the GDP of the US? And then what about China?"
    )
    assert category == "Multi-Step"


# ---------------------------------------------------------------------------
# Code queries
# ---------------------------------------------------------------------------

def test_code_write_function():
    category, *_ = classify_query("Write a Python function to sort a list")
    assert category == "Code Generation"


def test_code_debug():
    category, *_ = classify_query("Debug this JavaScript error: TypeError undefined is not a function")
    assert category == "Code Generation"


def test_code_implement():
    category, *_ = classify_query("Implement a binary search tree in Rust")
    assert category == "Code Generation"


# ---------------------------------------------------------------------------
# Complex queries
# ---------------------------------------------------------------------------

def test_complex_prove():
    category, *_ = classify_query("Prove that sqrt(2) is irrational")
    assert category == "Complex Reasoning"


def test_complex_derive():
    category, *_ = classify_query("Derive the quadratic formula step by step")
    assert category == "Complex Reasoning"


def test_complex_optimize():
    category, *_ = classify_query("Optimize this approach for O(n log n) and prove its correctness formally")
    assert category == "Complex Reasoning"


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

def test_empty_query_defaults():
    """Empty or whitespace query should not crash."""
    result = classify_query("")
    assert result is not None
    assert len(result) == 6

    result2 = classify_query("   ")
    assert result2 is not None
    assert len(result2) == 6


def test_short_query_simple_bias():
    """Short queries should bias toward simple."""
    category, *_ = classify_query("hello")
    assert category == "Simple Fact" or category == "Moderate"
    # At minimum the short-query heuristic fires


def test_long_query_complex_bias():
    """Long technical queries (60+ words) should bias toward complex."""
    long_query = (
        "Given a distributed system with multiple microservices communicating "
        "over asynchronous message queues, where each service maintains its own "
        "database and uses eventual consistency, analyze the trade-offs between "
        "using a saga pattern versus two-phase commit for maintaining data integrity "
        "across service boundaries. Consider the implications for system throughput, "
        "latency, fault tolerance, and operational complexity. Additionally, discuss "
        "how the CAP theorem constrains the design choices available and what "
        "monitoring strategies would be needed to detect and resolve inconsistencies "
        "in a production environment with hundreds of services processing millions "
        "of transactions per day across multiple geographic regions."
    )
    category, mode, budget, colour, reasons, scores = classify_query(long_query)
    # Long query heuristic should have fired
    assert any("long query" in r for r in reasons) or scores["complex"] > 0


# ---------------------------------------------------------------------------
# Return structure tests
# ---------------------------------------------------------------------------

def test_returns_correct_structure():
    """classify_query must return a 6-tuple: (category, mode, budget, colour, reasons, scores)."""
    result = classify_query("What is the capital of France?")
    assert isinstance(result, tuple)
    assert len(result) == 6

    category, mode, budget, colour, reasons, scores = result
    assert isinstance(category, str)
    assert isinstance(mode, str)
    assert budget is None or isinstance(budget, int)
    assert isinstance(colour, str)
    assert isinstance(reasons, list)
    assert isinstance(scores, dict)


def test_mode_mapping():
    """Verify each category maps to the correct reasoning mode."""
    # Simple -> OFF
    _, mode, *_ = classify_query("What is the capital of France?")
    assert mode == "OFF"

    # Moderate -> Low Effort
    _, mode, *_ = classify_query("Explain the difference between TCP and UDP")
    assert mode == "Low Effort"

    # Multi-step -> ON
    _, mode, *_ = classify_query("Calculate the compound interest on $10,000 at 5%")
    assert mode == "ON"

    # Code -> ON
    _, mode, *_ = classify_query("Write a Python function to sort a list")
    assert mode == "ON"

    # Complex -> ON
    _, mode, *_ = classify_query("Prove that sqrt(2) is irrational")
    assert mode == "ON"


def test_budget_mapping():
    """Verify budget values: simple=None, multistep=2048, code=4096, complex=8192."""
    # Simple -> None
    _, _, budget, *_ = classify_query("What is the capital of France?")
    assert budget is None

    # Moderate -> None
    _, _, budget, *_ = classify_query("Explain the difference between TCP and UDP")
    assert budget is None

    # Multi-step -> 2048
    _, _, budget, *_ = classify_query("Calculate the compound interest on $10,000 at 5%")
    assert budget == 2048

    # Code -> 4096
    _, _, budget, *_ = classify_query("Write a Python function to sort a list")
    assert budget == 4096

    # Complex -> 8192
    _, _, budget, *_ = classify_query("Prove that sqrt(2) is irrational")
    assert budget == 8192
