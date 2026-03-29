"""
Unit tests for the persistence module (ChatDB).
"""

import json
import os
import sys
import time

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from persistence import ChatDB


@pytest.fixture
def db(tmp_path):
    """Create a ChatDB backed by a temporary database file."""
    db_path = str(tmp_path / "test_chat.db")
    return ChatDB(db_path=db_path)


# ---------------------------------------------------------------------------
# Conversation CRUD
# ---------------------------------------------------------------------------

def test_create_conversation(db):
    """create_conversation should return an integer ID."""
    cid = db.create_conversation(title="Test Chat")
    assert isinstance(cid, int)
    assert cid > 0


def test_save_and_get_messages(db):
    """Save messages then retrieve them and verify content."""
    cid = db.create_conversation(title="Msg Test")
    db.save_message(cid, role="user", content="Hello!")
    db.save_message(cid, role="assistant", content="Hi there!", reasoning_tokens=10, content_tokens=5)

    messages = db.get_messages(cid)
    assert len(messages) == 2
    assert messages[0]["role"] == "user"
    assert messages[0]["content"] == "Hello!"
    assert messages[1]["role"] == "assistant"
    assert messages[1]["content"] == "Hi there!"
    assert messages[1]["reasoning_tokens"] == 10
    assert messages[1]["content_tokens"] == 5


def test_get_conversations_ordered(db):
    """Multiple conversations should be returned most-recently-updated first."""
    cid1 = db.create_conversation(title="First")
    time.sleep(0.05)
    cid2 = db.create_conversation(title="Second")
    time.sleep(0.05)
    # Update the first conversation so it becomes most recent
    db.save_message(cid1, role="user", content="update")

    convos = db.get_conversations()
    assert len(convos) == 2
    # First conversation was updated last, so it should be first
    assert convos[0]["id"] == cid1
    assert convos[1]["id"] == cid2


def test_delete_conversation(db):
    """Deleting a conversation should remove it and its messages."""
    cid = db.create_conversation(title="To Delete")
    db.save_message(cid, role="user", content="bye")
    db.delete_conversation(cid)

    convos = db.get_conversations()
    assert all(c["id"] != cid for c in convos)

    messages = db.get_messages(cid)
    assert len(messages) == 0


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

def test_export_json(db):
    """Export as JSON should produce valid JSON with conversation and messages."""
    cid = db.create_conversation(title="JSON Export")
    db.save_message(cid, role="user", content="Test message")

    exported = db.export_conversation(cid, format="json")
    data = json.loads(exported)
    assert "conversation" in data
    assert "messages" in data
    assert data["conversation"]["title"] == "JSON Export"
    assert len(data["messages"]) == 1


def test_export_markdown(db):
    """Export as markdown should contain expected headers and content."""
    cid = db.create_conversation(title="MD Export")
    db.save_message(cid, role="user", content="Hello markdown")
    db.save_message(cid, role="assistant", content="Response here", mode="ON")

    exported = db.export_conversation(cid, format="markdown")
    assert "# MD Export" in exported
    assert "## User" in exported
    assert "## Assistant" in exported
    assert "Hello markdown" in exported
    assert "Response here" in exported


# ---------------------------------------------------------------------------
# Usage stats
# ---------------------------------------------------------------------------

def test_usage_stats(db):
    """Stats should aggregate token counts and costs across assistant messages."""
    cid = db.create_conversation(title="Stats Test")
    db.save_message(cid, role="user", content="q1")
    db.save_message(
        cid, role="assistant", content="a1",
        reasoning_tokens=100, content_tokens=50, elapsed=1.5, cost=0.01,
    )
    db.save_message(cid, role="user", content="q2")
    db.save_message(
        cid, role="assistant", content="a2",
        reasoning_tokens=200, content_tokens=80, elapsed=2.5, cost=0.02,
    )

    stats = db.get_usage_stats()
    assert stats["total_conversations"] == 1
    assert stats["total_messages"] == 2  # Only assistant messages counted
    assert stats["total_reasoning_tokens"] == 300
    assert stats["total_content_tokens"] == 130
    assert abs(stats["total_cost"] - 0.03) < 1e-9
    assert abs(stats["avg_response_time"] - 2.0) < 1e-9


def test_empty_db_stats(db):
    """Empty database should return zero stats without errors."""
    stats = db.get_usage_stats()
    assert stats["total_conversations"] == 0
    assert stats["total_messages"] == 0
    assert stats["total_reasoning_tokens"] == 0
    assert stats["total_content_tokens"] == 0
    assert stats["total_cost"] == 0
    assert stats["avg_response_time"] == 0
