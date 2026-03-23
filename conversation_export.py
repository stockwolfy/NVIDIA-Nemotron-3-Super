"""
Conversation Export — Save and load chat histories.
Supports JSON and Markdown formats.
"""

import json
import os
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Optional


@dataclass
class ConversationEntry:
    role: str
    content: str
    reasoning: str = ""
    timestamp: str = ""
    reasoning_tokens: int = 0
    content_tokens: int = 0
    mode: str = ""


@dataclass
class Conversation:
    id: str = ""
    title: str = ""
    model: str = ""
    created_at: str = ""
    messages: list[dict] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.id:
            self.id = f"conv_{int(time.time())}_{os.urandom(4).hex()}"
        if not self.created_at:
            self.created_at = datetime.now().isoformat()

    def add_message(self, role: str, content: str, reasoning: str = "", mode: str = "",
                    reasoning_tokens: int = 0, content_tokens: int = 0):
        self.messages.append({
            "role": role, "content": content, "reasoning": reasoning,
            "timestamp": datetime.now().isoformat(), "mode": mode,
            "reasoning_tokens": reasoning_tokens, "content_tokens": content_tokens,
        })

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(asdict(self), indent=indent, ensure_ascii=False)

    def to_markdown(self) -> str:
        lines = [
            f"# {self.title or 'Conversation'}",
            f"**Model:** {self.model}",
            f"**Date:** {self.created_at}",
            "",
        ]
        for msg in self.messages:
            role = msg["role"].capitalize()
            mode_str = f" [{msg.get('mode', '')}]" if msg.get("mode") else ""
            lines.append(f"## {role}{mode_str}")
            if msg.get("reasoning"):
                lines.append(f"\n<details><summary>Reasoning ({msg.get('reasoning_tokens', 0)} tokens)</summary>\n")
                lines.append(f"```\n{msg['reasoning']}\n```\n")
                lines.append("</details>\n")
            lines.append(msg["content"])
            lines.append("")
        stats = self.metadata.get("stats", {})
        if stats:
            lines.extend(["---", f"Total messages: {len(self.messages)}",
                          f"Total reasoning tokens: {stats.get('total_reasoning_tokens', 0)}",
                          f"Total content tokens: {stats.get('total_content_tokens', 0)}"])
        return "\n".join(lines)

    @classmethod
    def from_json(cls, data: str) -> "Conversation":
        d = json.loads(data)
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    @classmethod
    def from_file(cls, path: str) -> "Conversation":
        with open(path) as f:
            return cls.from_json(f.read())

    def save(self, directory: str = "conversations", fmt: str = "json") -> str:
        Path(directory).mkdir(parents=True, exist_ok=True)
        safe_title = (self.title or self.id).replace(" ", "_")[:50]
        if fmt == "json":
            path = os.path.join(directory, f"{safe_title}.json")
            with open(path, "w") as f:
                f.write(self.to_json())
        elif fmt == "markdown":
            path = os.path.join(directory, f"{safe_title}.md")
            with open(path, "w") as f:
                f.write(self.to_markdown())
        else:
            raise ValueError(f"Unsupported format: {fmt}")
        return path

    @classmethod
    def from_gradio_history(cls, history: list[dict], title: str = "", model: str = "") -> "Conversation":
        conv = cls(title=title, model=model)
        for msg in history:
            conv.messages.append({
                "role": msg.get("role", "user"),
                "content": msg.get("content", ""),
                "reasoning": "",
                "timestamp": datetime.now().isoformat(),
                "mode": "",
                "reasoning_tokens": 0,
                "content_tokens": 0,
            })
        return conv


def list_conversations(directory: str = "conversations") -> list[dict]:
    """List all saved conversations."""
    results = []
    p = Path(directory)
    if not p.exists():
        return results
    for f in sorted(p.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            conv = Conversation.from_file(str(f))
            results.append({
                "id": conv.id, "title": conv.title or f.stem,
                "messages": len(conv.messages), "created_at": conv.created_at,
                "path": str(f),
            })
        except Exception:
            pass
    return results
