"""Shared helper functions for Nemotron 3 Super demos."""

import html


def esc(text: str) -> str:
    """HTML-escape text."""
    return html.escape(text)


def approx_token_count(text: str) -> int:
    """Approximate token count by whitespace splitting."""
    if not text:
        return 0
    return len(text.split())


def format_reasoning_html(reasoning_text: str) -> str:
    """Wrap reasoning text in a styled green block."""
    if not reasoning_text:
        return ""
    return (
        '<div class="reasoning-block">'
        '<div class="reasoning-label">Reasoning Trace</div>'
        f'{esc(reasoning_text)}'
        '</div>'
    )


def format_assistant_message(reasoning_text: str, content_text: str) -> str:
    """Build the full assistant message with optional reasoning block + answer."""
    parts = []
    if reasoning_text:
        parts.append(format_reasoning_html(reasoning_text))
    if content_text:
        parts.append(content_text)
    return "\n".join(parts) if parts else ""


def stats_html(reasoning_tokens: int, content_tokens: int, elapsed: float) -> str:
    """Build the sidebar stats display."""
    return (
        f'<div class="stats-row"><span class="stats-label">Reasoning</span>'
        f'<span class="stats-value">{reasoning_tokens} tokens</span></div>'
        f'<div class="stats-row"><span class="stats-label">Content</span>'
        f'<span class="stats-value">{content_tokens} tokens</span></div>'
        f'<div class="stats-row"><span class="stats-label">Time</span>'
        f'<span class="stats-value">{elapsed:.1f}s</span></div>'
    )


def trace_html(reasoning_text: str, reasoning_tokens: int, content_tokens: int, elapsed: float) -> str:
    """Build the reasoning trace accordion content."""
    parts = ['<div class="trace-panel">']
    if reasoning_text:
        parts.append(
            f'<div style="color:#4d7a00; font-weight:700; font-size:0.7rem; '
            f'text-transform:uppercase; margin-bottom:6px;">Reasoning Tokens</div>'
            f'<div style="color:#76b900; white-space:pre-wrap; margin-bottom:12px;">'
            f'{esc(reasoning_text)}</div>'
        )
    else:
        parts.append(
            '<div style="color:#8b949e; margin-bottom:12px;">Reasoning was disabled for this response.</div>'
        )
    parts.append(
        f'<div style="border-top:1px solid #30363d; padding-top:8px; margin-top:4px;">'
        f'<span style="color:#8b949e;">Reasoning tokens:</span> '
        f'<span style="color:#76b900;">{reasoning_tokens}</span> · '
        f'<span style="color:#8b949e;">Content tokens:</span> '
        f'<span style="color:#e6edf3;">{content_tokens}</span> · '
        f'<span style="color:#8b949e;">Time:</span> '
        f'<span style="color:#e6edf3;">{elapsed:.1f}s</span>'
        f'</div>'
    )
    parts.append('</div>')
    return "\n".join(parts)


def build_extra_body(mode: str, budget: int = None) -> dict:
    """Build the extra_body parameter for the API call based on reasoning mode."""
    if mode == "OFF":
        return {"chat_template_kwargs": {"enable_thinking": False}}
    elif mode == "Low Effort":
        return {"chat_template_kwargs": {"enable_thinking": True, "low_effort": True}}
    else:
        body = {"chat_template_kwargs": {"enable_thinking": True}}
        if budget:
            # body["reasoning_budget"] = budget
        return body
