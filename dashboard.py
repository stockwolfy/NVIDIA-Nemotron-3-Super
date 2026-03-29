"""
NVIDIA Token Efficiency Dashboard — Gradio App (port 7868)

Historical analytics dashboard that reads from the ChatDB persistence layer.
Shows token distribution, cost tracking, mode usage, and trend data.
"""

import html as htmlmod

import gradio as gr

from persistence import ChatDB

# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------

db = ChatDB()

# ---------------------------------------------------------------------------
# Theme (NVIDIA dark theme — shared across all apps)
# ---------------------------------------------------------------------------

NVIDIA_THEME = gr.themes.Base(
    primary_hue=gr.themes.Color(
        c50="#f0fdf0", c100="#dcfce7", c200="#bbf7d0", c300="#86efac",
        c400="#4ade80", c500="#76b900", c600="#65a300", c700="#4d7a00",
        c800="#365200", c900="#1a2900", c950="#0d1500",
    ),
    secondary_hue=gr.themes.colors.neutral,
    neutral_hue=gr.themes.colors.gray,
    font=gr.themes.GoogleFont("Inter"),
    font_mono=gr.themes.GoogleFont("JetBrains Mono"),
).set(
    body_background_fill="#0d1117",
    body_background_fill_dark="#0d1117",
    body_text_color="#e6edf3",
    body_text_color_dark="#e6edf3",
    block_background_fill="#161b22",
    block_background_fill_dark="#161b22",
    block_border_color="#30363d",
    block_border_color_dark="#30363d",
    block_label_text_color="#8b949e",
    block_label_text_color_dark="#8b949e",
    block_title_text_color="#e6edf3",
    block_title_text_color_dark="#e6edf3",
    input_background_fill="#0d1117",
    input_background_fill_dark="#0d1117",
    input_border_color="#30363d",
    input_border_color_dark="#30363d",
    button_primary_background_fill="#76b900",
    button_primary_background_fill_dark="#76b900",
    button_primary_text_color="#ffffff",
    button_primary_text_color_dark="#ffffff",
    button_primary_background_fill_hover="#65a300",
    button_primary_background_fill_hover_dark="#65a300",
    button_secondary_background_fill="#21262d",
    button_secondary_background_fill_dark="#21262d",
    button_secondary_text_color="#e6edf3",
    button_secondary_text_color_dark="#e6edf3",
    button_secondary_border_color="#30363d",
    button_secondary_border_color_dark="#30363d",
)

CSS = """
.banner-container {
    text-align: center;
    padding: 20px 0 10px 0;
}
.banner-title {
    font-size: 1.8rem;
    font-weight: 700;
    color: #76b900;
    margin-bottom: 4px;
}
.banner-subtitle {
    font-size: 0.95rem;
    color: #8b949e;
}
.nvidia-badge {
    display: inline-block;
    background: linear-gradient(135deg, #76b900, #4d7a00);
    color: white;
    padding: 2px 10px;
    border-radius: 4px;
    font-weight: 700;
    font-size: 2.2rem;
    margin-right: 8px;
    vertical-align: middle;
}
.stat-card {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 16px 20px;
    text-align: center;
    min-width: 140px;
    display: inline-block;
    margin: 6px;
}
.stat-card .stat-value {
    font-size: 1.6rem;
    font-weight: 700;
    color: #76b900;
    font-family: 'JetBrains Mono', monospace;
}
.stat-card .stat-label {
    font-size: 0.8rem;
    color: #8b949e;
    margin-top: 4px;
}
.empty-state {
    text-align: center;
    padding: 40px 20px;
    color: #8b949e;
    font-size: 0.95rem;
}
.empty-state .icon {
    font-size: 2.5rem;
    margin-bottom: 10px;
}
footer { display: none !important; }
"""

PORT = 7868

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def esc(text):
    return htmlmod.escape(str(text))


EMPTY_STATE_HTML = (
    '<div class="empty-state">'
    '<div class="icon">No data yet</div>'
    '<p>No conversations have been recorded yet.</p>'
    '<p style="color:#58a6ff;">Use the main Nemotron 3 Super app to generate conversations,<br>'
    'then return here to see your analytics.</p>'
    '</div>'
)


# ---------------------------------------------------------------------------
# Dashboard data builders
# ---------------------------------------------------------------------------


def build_overview_html():
    """Build the usage overview stat cards."""
    stats = db.get_usage_stats()
    if stats["total_conversations"] == 0:
        return EMPTY_STATE_HTML

    total_tokens = stats["total_reasoning_tokens"] + stats["total_content_tokens"]
    return (
        '<div style="display:flex; flex-wrap:wrap; justify-content:center; gap:8px;">'
        f'<div class="stat-card"><div class="stat-value">{stats["total_conversations"]}</div>'
        f'<div class="stat-label">Conversations</div></div>'
        f'<div class="stat-card"><div class="stat-value">{stats["total_messages"]}</div>'
        f'<div class="stat-label">Messages</div></div>'
        f'<div class="stat-card"><div class="stat-value">{total_tokens:,}</div>'
        f'<div class="stat-label">Total Tokens</div></div>'
        f'<div class="stat-card"><div class="stat-value">${stats["total_cost"]:.4f}</div>'
        f'<div class="stat-label">Estimated Cost</div></div>'
        f'<div class="stat-card"><div class="stat-value">{stats["avg_response_time"]:.1f}s</div>'
        f'<div class="stat-label">Avg Response Time</div></div>'
        '</div>'
    )


def build_token_distribution_html():
    """Bar chart showing reasoning vs content tokens per recent conversation."""
    conversations = db.get_conversations()[:15]  # Last 15
    if not conversations:
        return EMPTY_STATE_HTML

    rows = []
    for conv in conversations:
        msgs = db.get_messages(conv["id"])
        r_total = sum(m["reasoning_tokens"] for m in msgs)
        c_total = sum(m["content_tokens"] for m in msgs)
        total = r_total + c_total
        if total == 0:
            continue
        rows.append((conv["id"], conv["title"] or f"Conv {conv['id']}", r_total, c_total, total))

    if not rows:
        return EMPTY_STATE_HTML

    max_total = max(r[4] for r in rows)

    html_parts = [
        '<div style="font-family: \'JetBrains Mono\', monospace; font-size: 0.8rem;">',
        '<div style="display:flex; gap:12px; margin-bottom:10px;">'
        '<span style="color:#76b900;">Reasoning</span>'
        '<span style="color:#58a6ff;">Content</span>'
        '</div>',
    ]

    for cid, title, r_tok, c_tok, total in rows:
        r_pct = (r_tok / max_total) * 100 if max_total else 0
        c_pct = (c_tok / max_total) * 100 if max_total else 0
        label = esc(title[:25])
        html_parts.append(
            f'<div style="margin:6px 0;">'
            f'<div style="color:#8b949e; font-size:0.75rem; margin-bottom:2px;">{label} ({total:,} tokens)</div>'
            f'<div style="display:flex; height:18px; background:#21262d; border-radius:3px; overflow:hidden;">'
            f'<div style="width:{r_pct:.1f}%; background:#76b900;"></div>'
            f'<div style="width:{c_pct:.1f}%; background:#58a6ff;"></div>'
            f'</div>'
            f'</div>'
        )
    html_parts.append('</div>')
    return "\n".join(html_parts)


def build_cost_tracker_html():
    """Table showing cost per conversation."""
    conversations = db.get_conversations()
    if not conversations:
        return EMPTY_STATE_HTML

    header = (
        '<table style="width:100%; border-collapse:collapse; font-family:\'JetBrains Mono\', monospace; font-size:0.78rem;">'
        '<thead><tr style="border-bottom:1px solid #30363d;">'
        '<th style="text-align:left; padding:8px; color:#8b949e;">ID</th>'
        '<th style="text-align:left; padding:8px; color:#8b949e;">Title</th>'
        '<th style="text-align:right; padding:8px; color:#8b949e;">Messages</th>'
        '<th style="text-align:right; padding:8px; color:#8b949e;">Tokens</th>'
        '<th style="text-align:right; padding:8px; color:#8b949e;">Cost</th>'
        '<th style="text-align:right; padding:8px; color:#8b949e;">Avg Time</th>'
        '</tr></thead><tbody>'
    )
    rows = []
    for conv in conversations[:20]:
        msgs = db.get_messages(conv["id"])
        assistant_msgs = [m for m in msgs if m["role"] == "assistant"]
        total_tokens = sum(m["reasoning_tokens"] + m["content_tokens"] for m in assistant_msgs)
        total_cost = sum(m["estimated_cost"] for m in assistant_msgs)
        avg_time = (
            sum(m["elapsed_seconds"] for m in assistant_msgs) / len(assistant_msgs)
            if assistant_msgs else 0.0
        )
        title = esc((conv["title"] or f"Conv {conv['id']}")[:30])
        rows.append(
            f'<tr style="border-bottom:1px solid #21262d;">'
            f'<td style="padding:6px 8px; color:#e6edf3;">{conv["id"]}</td>'
            f'<td style="padding:6px 8px; color:#e6edf3;">{title}</td>'
            f'<td style="padding:6px 8px; text-align:right; color:#e6edf3;">{len(msgs)}</td>'
            f'<td style="padding:6px 8px; text-align:right; color:#76b900;">{total_tokens:,}</td>'
            f'<td style="padding:6px 8px; text-align:right; color:#f0883e;">${total_cost:.6f}</td>'
            f'<td style="padding:6px 8px; text-align:right; color:#58a6ff;">{avg_time:.1f}s</td>'
            f'</tr>'
        )

    return header + "\n".join(rows) + "</tbody></table>"


def build_mode_distribution_html():
    """Pie-chart-style breakdown of mode usage (ON / Low Effort / OFF)."""
    conversations = db.get_conversations()
    if not conversations:
        return EMPTY_STATE_HTML

    mode_counts = {"ON": 0, "Low Effort": 0, "OFF": 0, "Other": 0}
    for conv in conversations:
        msgs = db.get_messages(conv["id"])
        for m in msgs:
            if m["role"] != "assistant":
                continue
            mode = m.get("mode", "")
            if mode in mode_counts:
                mode_counts[mode] += 1
            elif mode:
                mode_counts["Other"] += 1

    total = sum(mode_counts.values())
    if total == 0:
        return EMPTY_STATE_HTML

    colours = {"ON": "#76b900", "Low Effort": "#f0883e", "OFF": "#58a6ff", "Other": "#8b949e"}

    # Build a horizontal stacked bar as a visual pie-chart alternative
    html_parts = [
        '<div style="font-family:\'JetBrains Mono\', monospace; font-size:0.82rem;">',
        '<div style="display:flex; height:32px; border-radius:6px; overflow:hidden; margin-bottom:14px;">',
    ]
    for mode_name in ["ON", "Low Effort", "OFF", "Other"]:
        count = mode_counts[mode_name]
        if count == 0:
            continue
        pct = (count / total) * 100
        c = colours[mode_name]
        html_parts.append(
            f'<div style="width:{pct:.1f}%; background:{c}; display:flex; align-items:center; '
            f'justify-content:center; color:#fff; font-size:0.7rem; font-weight:700;">'
            f'{pct:.0f}%</div>'
        )
    html_parts.append('</div>')

    # Legend
    for mode_name in ["ON", "Low Effort", "OFF", "Other"]:
        count = mode_counts[mode_name]
        if count == 0:
            continue
        pct = (count / total) * 100
        c = colours[mode_name]
        html_parts.append(
            f'<div style="display:flex; align-items:center; margin:4px 0;">'
            f'<span style="display:inline-block; width:12px; height:12px; '
            f'background:{c}; border-radius:2px; margin-right:8px;"></span>'
            f'<span style="color:#e6edf3;">{mode_name}</span>'
            f'<span style="color:#8b949e; margin-left:auto;">{count} ({pct:.1f}%)</span>'
            f'</div>'
        )
    html_parts.append('</div>')
    return "\n".join(html_parts)


def build_trends_html():
    """Table showing the last 20 assistant messages with colour coding."""
    conversations = db.get_conversations()
    if not conversations:
        return EMPTY_STATE_HTML

    # Gather all assistant messages across conversations, most recent first
    all_msgs = []
    for conv in conversations:
        msgs = db.get_messages(conv["id"])
        for m in msgs:
            if m["role"] == "assistant":
                all_msgs.append(m)

    # Sort by timestamp descending, take last 20
    all_msgs.sort(key=lambda m: m["timestamp"], reverse=True)
    recent = all_msgs[:20]

    if not recent:
        return EMPTY_STATE_HTML

    header = (
        '<table style="width:100%; border-collapse:collapse; font-family:\'JetBrains Mono\', monospace; font-size:0.78rem;">'
        '<thead><tr style="border-bottom:1px solid #30363d;">'
        '<th style="text-align:left; padding:8px; color:#8b949e;">Time</th>'
        '<th style="text-align:left; padding:8px; color:#8b949e;">Mode</th>'
        '<th style="text-align:right; padding:8px; color:#8b949e;">Reasoning</th>'
        '<th style="text-align:right; padding:8px; color:#8b949e;">Content</th>'
        '<th style="text-align:right; padding:8px; color:#8b949e;">Time (s)</th>'
        '<th style="text-align:right; padding:8px; color:#8b949e;">Cost</th>'
        '</tr></thead><tbody>'
    )

    rows = []
    for m in recent:
        # Colour code by mode
        mode = m.get("mode", "")
        mode_colours = {"ON": "#76b900", "Low Effort": "#f0883e", "OFF": "#58a6ff"}
        mc = mode_colours.get(mode, "#8b949e")

        # Colour code elapsed: green < 5s, orange 5-15s, red > 15s
        elapsed = m["elapsed_seconds"]
        if elapsed < 5:
            tc = "#76b900"
        elif elapsed < 15:
            tc = "#f0883e"
        else:
            tc = "#f85149"

        ts = esc(m["timestamp"][:19])
        rows.append(
            f'<tr style="border-bottom:1px solid #21262d;">'
            f'<td style="padding:6px 8px; color:#8b949e;">{ts}</td>'
            f'<td style="padding:6px 8px; color:{mc};">{esc(mode or "—")}</td>'
            f'<td style="padding:6px 8px; text-align:right; color:#76b900;">{m["reasoning_tokens"]:,}</td>'
            f'<td style="padding:6px 8px; text-align:right; color:#58a6ff;">{m["content_tokens"]:,}</td>'
            f'<td style="padding:6px 8px; text-align:right; color:{tc};">{elapsed:.1f}</td>'
            f'<td style="padding:6px 8px; text-align:right; color:#f0883e;">${m["estimated_cost"]:.6f}</td>'
            f'</tr>'
        )

    return header + "\n".join(rows) + "</tbody></table>"


def refresh_all():
    """Rebuild all dashboard panels."""
    return (
        build_overview_html(),
        build_token_distribution_html(),
        build_cost_tracker_html(),
        build_mode_distribution_html(),
        build_trends_html(),
    )


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------


def build_ui():
    with gr.Blocks(title="Token Efficiency Dashboard") as demo:

        # Banner
        gr.HTML(
            '<div class="banner-container">'
            '<div class="banner-title">'
            '<span class="nvidia-badge">NVIDIA</span> Token Efficiency Dashboard'
            '</div>'
            '<div class="banner-subtitle">'
            'Historical analytics for Nemotron 3 Super conversations'
            '</div>'
            '</div>'
        )

        refresh_btn = gr.Button("Refresh Dashboard", variant="primary")

        gr.Markdown("### Usage Overview")
        overview_panel = gr.HTML(build_overview_html())

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### Token Distribution")
                token_dist_panel = gr.HTML(build_token_distribution_html())
            with gr.Column(scale=1):
                gr.Markdown("### Mode Distribution")
                mode_dist_panel = gr.HTML(build_mode_distribution_html())

        gr.Markdown("### Cost Tracker")
        cost_panel = gr.HTML(build_cost_tracker_html())

        gr.Markdown("### Recent Trends (Last 20 Responses)")
        trends_panel = gr.HTML(build_trends_html())

        # Refresh handler
        refresh_btn.click(
            refresh_all,
            outputs=[overview_panel, token_dist_panel, cost_panel, mode_dist_panel, trends_panel],
        )

    return demo


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    demo = build_ui()
    demo.launch(server_port=PORT, share=False, theme=NVIDIA_THEME, css=CSS)
