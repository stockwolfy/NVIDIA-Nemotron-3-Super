"""
Conversation persistence with SQLite for Nemotron 3 Super.

Saves and loads chat conversations, messages, and usage statistics.
Uses only sqlite3 from the standard library.
"""

import json
import sqlite3
import datetime


class ChatDB:
    """SQLite-backed storage for chat conversations and messages."""

    def __init__(self, db_path="chat_history.db"):
        self.db_path = db_path
        self._create_tables()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _connect(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _create_tables(self):
        conn = self._connect()
        try:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS conversations (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    title       TEXT    NOT NULL DEFAULT '',
                    created_at  TEXT    NOT NULL,
                    updated_at  TEXT    NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS messages (
                    id                INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id   INTEGER NOT NULL,
                    role              TEXT    NOT NULL,
                    content           TEXT    NOT NULL DEFAULT '',
                    reasoning_text    TEXT    NOT NULL DEFAULT '',
                    mode              TEXT    NOT NULL DEFAULT '',
                    budget            INTEGER,
                    reasoning_tokens  INTEGER NOT NULL DEFAULT 0,
                    content_tokens    INTEGER NOT NULL DEFAULT 0,
                    elapsed_seconds   REAL    NOT NULL DEFAULT 0.0,
                    estimated_cost    REAL    NOT NULL DEFAULT 0.0,
                    timestamp         TEXT    NOT NULL,
                    FOREIGN KEY (conversation_id) REFERENCES conversations(id)
                        ON DELETE CASCADE
                )
            """)
            conn.commit()
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def create_conversation(self, title=""):
        """Create a new conversation and return its id."""
        now = datetime.datetime.utcnow().isoformat()
        conn = self._connect()
        try:
            cur = conn.execute(
                "INSERT INTO conversations (title, created_at, updated_at) VALUES (?, ?, ?)",
                (title, now, now),
            )
            conn.commit()
            return cur.lastrowid
        finally:
            conn.close()

    def save_message(
        self,
        conversation_id,
        role,
        content,
        reasoning_text="",
        mode="",
        budget=None,
        reasoning_tokens=0,
        content_tokens=0,
        elapsed=0.0,
        cost=0.0,
    ):
        """Insert a message into the given conversation."""
        now = datetime.datetime.utcnow().isoformat()
        conn = self._connect()
        try:
            conn.execute(
                """
                INSERT INTO messages
                    (conversation_id, role, content, reasoning_text, mode, budget,
                     reasoning_tokens, content_tokens, elapsed_seconds, estimated_cost, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    conversation_id, role, content, reasoning_text, mode,
                    budget, reasoning_tokens, content_tokens, elapsed, cost, now,
                ),
            )
            # Touch the conversation's updated_at
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (now, conversation_id),
            )
            conn.commit()
        finally:
            conn.close()

    def get_conversations(self):
        """Return all conversations ordered by most recently updated first."""
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM conversations ORDER BY updated_at DESC"
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def get_messages(self, conversation_id):
        """Return all messages for a conversation ordered by timestamp."""
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM messages WHERE conversation_id = ? ORDER BY timestamp ASC",
                (conversation_id,),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def delete_conversation(self, conversation_id):
        """Delete a conversation and all its messages."""
        conn = self._connect()
        try:
            conn.execute("DELETE FROM messages WHERE conversation_id = ?", (conversation_id,))
            conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
            conn.commit()
        finally:
            conn.close()

    def export_conversation(self, conversation_id, format="json"):
        """Export a conversation as a JSON or Markdown string.

        Args:
            conversation_id: The conversation to export.
            format: "json" or "markdown".

        Returns:
            Formatted string with the conversation data.
        """
        conn = self._connect()
        try:
            conv_row = conn.execute(
                "SELECT * FROM conversations WHERE id = ?", (conversation_id,)
            ).fetchone()
            if conv_row is None:
                return ""

            conv = dict(conv_row)
            messages = self.get_messages(conversation_id)

            if format == "markdown":
                lines = []
                title = conv.get("title") or f"Conversation {conv['id']}"
                lines.append(f"# {title}")
                lines.append(f"Created: {conv['created_at']}")
                lines.append("")
                for msg in messages:
                    role_label = msg["role"].capitalize()
                    lines.append(f"## {role_label}")
                    if msg.get("reasoning_text"):
                        lines.append(f"> **Reasoning:** {msg['reasoning_text']}")
                    lines.append(msg["content"])
                    meta_parts = []
                    if msg.get("mode"):
                        meta_parts.append(f"Mode: {msg['mode']}")
                    if msg.get("reasoning_tokens"):
                        meta_parts.append(f"Reasoning tokens: {msg['reasoning_tokens']}")
                    if msg.get("content_tokens"):
                        meta_parts.append(f"Content tokens: {msg['content_tokens']}")
                    if msg.get("elapsed_seconds"):
                        meta_parts.append(f"Time: {msg['elapsed_seconds']:.1f}s")
                    if msg.get("estimated_cost"):
                        meta_parts.append(f"Cost: ${msg['estimated_cost']:.6f}")
                    if meta_parts:
                        lines.append(f"*{' | '.join(meta_parts)}*")
                    lines.append("")
                return "\n".join(lines)

            # Default: JSON
            data = {
                "conversation": conv,
                "messages": messages,
            }
            return json.dumps(data, indent=2, default=str)
        finally:
            conn.close()

    def get_usage_stats(self):
        """Return aggregate usage statistics across all conversations.

        Returns:
            dict with total_conversations, total_messages, total_reasoning_tokens,
            total_content_tokens, total_cost, avg_response_time.
        """
        conn = self._connect()
        try:
            conv_count = conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
            row = conn.execute("""
                SELECT
                    COUNT(*)                    AS total_messages,
                    COALESCE(SUM(reasoning_tokens), 0) AS total_reasoning_tokens,
                    COALESCE(SUM(content_tokens), 0)   AS total_content_tokens,
                    COALESCE(SUM(estimated_cost), 0)    AS total_cost,
                    COALESCE(AVG(elapsed_seconds), 0)   AS avg_response_time
                FROM messages
                WHERE role = 'assistant'
            """).fetchone()

            return {
                "total_conversations": conv_count,
                "total_messages": row["total_messages"],
                "total_reasoning_tokens": row["total_reasoning_tokens"],
                "total_content_tokens": row["total_content_tokens"],
                "total_cost": row["total_cost"],
                "avg_response_time": row["avg_response_time"],
            }
        finally:
            conn.close()
