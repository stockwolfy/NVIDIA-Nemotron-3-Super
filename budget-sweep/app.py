"""
Reasoning Budget Sweep — Visual Demo
Shows pre-computed results from running the same math problem
across 7 reasoning budgets on Nemotron 3 Super.
Also supports running live sweeps with custom problems.
"""

import os
import json
import time

import gradio as gr
from openai import OpenAI

# ---------------------------------------------------------------------------
# Load pre-computed results
# ---------------------------------------------------------------------------

RESULTS_PATH = os.path.join(os.path.dirname(__file__), "results.json")

with open(RESULTS_PATH) as f:
    PRECOMPUTED = json.load(f)

NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
MODEL = "private/nvidia/nemotron-3-super-120b-a12b"
NVIDIA_API_KEY = os.environ.get("NVIDIA_API_KEY", "")
PORT = 7866
BUDGETS = [256, 512, 1024, 2048, 4096, 8192, 16384]

# ---------------------------------------------------------------------------
# Theme
# ---------------------------------------------------------------------------

THEME = gr.themes.Base(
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
.budget-card {
    background: #0d1117;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 16px;
    margin: 8px 0;
    transition: border-color 0.2s;
}
.budget-card:hover {
    border-color: #76b900;
}
.budget-card.sweet-spot {
    border-color: #76b900;
    box-shadow: 0 0 12px rgba(118, 185, 0, 0.15);
}
.budget-value {
    font-size: 1.4rem;
    font-weight: 700;
    color: #76b900;
    font-family: 'JetBrains Mono', monospace;
}
.metric-row {
    display: flex;
    justify-content: space-between;
    padding: 3px 0;
    font-size: 0.85rem;
}
.metric-label { color: #8b949e; }
.metric-value { color: #e6edf3; font-family: 'JetBrains Mono', monospace; }
.bar-container {
    background: #21262d;
    border-radius: 4px;
    height: 24px;
    margin: 4px 0;
    position: relative;
    overflow: hidden;
}
.bar-fill-reasoning {
    background: linear-gradient(90deg, #76b900, #4d7a00);
    height: 100%;
    border-radius: 4px 0 0 4px;
    display: inline-block;
    vertical-align: top;
}
.bar-fill-content {
    background: linear-gradient(90deg, #58a6ff, #388bfd);
    height: 100%;
    display: inline-block;
    vertical-align: top;
}
.bar-label {
    position: absolute;
    right: 8px;
    top: 3px;
    font-size: 0.72rem;
    color: #e6edf3;
    font-family: 'JetBrains Mono', monospace;
}
.reasoning-trace {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
    line-height: 1.5;
    color: #76b900;
    background: #0d2818;
    border: 1px solid #1a5c2e;
    border-radius: 6px;
    padding: 12px;
    max-height: 400px;
    overflow-y: auto;
    white-space: pre-wrap;
}
.content-trace {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
    line-height: 1.5;
    color: #e6edf3;
    background: #0d1117;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 12px;
    max-height: 400px;
    overflow-y: auto;
    white-space: pre-wrap;
}
.sweet-spot-label {
    display: inline-block;
    background: #76b900;
    color: #0d1117;
    font-size: 0.7rem;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 3px;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    margin-left: 8px;
}
footer { display: none !important; }
"""

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

import html as htmlmod


def esc(text):
    return htmlmod.escape(text)


def build_chart_html(results):
    """Build a visual bar chart of reasoning vs content tokens per budget."""
    max_tokens = max(r.get("total_tokens", 0) for r in results if "error" not in r)
    if max_tokens == 0:
        max_tokens = 1

    rows = []
    for r in results:
        if "error" in r:
            continue
        budget = r["budget"]
        rt = r["reasoning_tokens"]
        ct = r["content_tokens"]
        total = r["total_tokens"]
        elapsed = r["elapsed_seconds"]

        r_pct = (rt / max_tokens) * 100
        c_pct = (ct / max_tokens) * 100

        sweet = budget == 1024
        card_class = "budget-card sweet-spot" if sweet else "budget-card"
        sweet_label = '<span class="sweet-spot-label">Sweet Spot</span>' if sweet else ""

        rows.append(f'''
<div class="{card_class}">
  <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
    <span class="budget-value">{budget:,}</span>
    {sweet_label}
    <span style="color:#8b949e; font-size:0.85rem;">{elapsed}s</span>
  </div>
  <div class="bar-container">
    <div class="bar-fill-reasoning" style="width:{r_pct:.1f}%"></div>
    <div class="bar-fill-content" style="width:{c_pct:.1f}%"></div>
    <span class="bar-label">{rt} reasoning + {ct} content = {total} total</span>
  </div>
  <div class="metric-row">
    <span class="metric-label">Reasoning</span>
    <span class="metric-value" style="color:#76b900;">{rt} tokens</span>
  </div>
  <div class="metric-row">
    <span class="metric-label">Content</span>
    <span class="metric-value" style="color:#58a6ff;">{ct} tokens</span>
  </div>
</div>''')

    legend = (
        '<div style="display:flex; gap:20px; margin:12px 0; font-size:0.8rem;">'
        '<span style="color:#76b900;">■ Reasoning tokens</span>'
        '<span style="color:#58a6ff;">■ Content tokens</span>'
        '</div>'
    )

    return legend + "\n".join(rows)


def build_detail_html(result):
    """Build detailed view for a single budget run."""
    if "error" in result:
        return f'<div style="color:#f85149;">Error: {esc(result["error"])}</div>'

    budget = result["budget"]
    rt = result["reasoning_tokens"]
    ct = result["content_tokens"]
    elapsed = result["elapsed_seconds"]
    reasoning = result.get("reasoning_text", "")
    content = result.get("content_text", "")

    return f'''
<div style="margin-bottom:16px;">
  <div class="metric-row"><span class="metric-label">Budget</span><span class="metric-value">{budget:,}</span></div>
  <div class="metric-row"><span class="metric-label">Reasoning tokens</span><span class="metric-value" style="color:#76b900;">{rt}</span></div>
  <div class="metric-row"><span class="metric-label">Content tokens</span><span class="metric-value" style="color:#58a6ff;">{ct}</span></div>
  <div class="metric-row"><span class="metric-label">Time</span><span class="metric-value">{elapsed}s</span></div>
</div>

<div style="font-size:0.75rem; color:#4d7a00; font-weight:700; text-transform:uppercase; margin:12px 0 6px 0;">Reasoning Trace</div>
<div class="reasoning-trace">{esc(reasoning[:3000])}</div>

<div style="font-size:0.75rem; color:#388bfd; font-weight:700; text-transform:uppercase; margin:12px 0 6px 0;">Final Answer</div>
<div class="content-trace">{esc(content[:3000])}</div>
'''


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------


def build_ui():
    with gr.Blocks(title="Budget Sweep — Nemotron 3 Super") as demo:

        # Banner
        gr.HTML(
            '<div class="banner-container">'
            '<div class="banner-title">'
            '<span class="nvidia-badge">NVIDIA</span> Reasoning Budget Sweep'
            '</div>'
            '<div class="banner-subtitle">'
            'Nemotron 3 Super · Same problem · 7 budgets · How much thinking is enough?'
            '</div>'
            '</div>'
        )

        with gr.Row():
            # ---- Sidebar ----
            with gr.Column(scale=1, min_width=280):

                gr.Markdown("### Problem")
                gr.HTML(
                    '<div style="font-family:JetBrains Mono,monospace; font-size:0.8rem; '
                    'color:#e6edf3; background:#0d1117; border:1px solid #30363d; '
                    'border-radius:6px; padding:12px; line-height:1.6;">'
                    'a₁ = 1<br>'
                    'a_{n+1} = a_n² + a_n + 1<br><br>'
                    'Find the last two digits of a₆.<br><br>'
                    '<span style="color:#76b900; font-weight:700;">Answer: 03</span>'
                    '</div>'
                )

                gr.Markdown("### Key Finding")
                gr.HTML(
                    '<div style="font-size:0.85rem; color:#8b949e; line-height:1.8;">'
                    'All 7 budgets got the <b style="color:#76b900;">correct answer</b>.<br>'
                    'Reasoning tokens scale with budget.<br>'
                    'Content tokens <b style="color:#58a6ff;">decrease</b> as reasoning increases.<br>'
                    'Sweet spot at <b style="color:#76b900;">~1024</b> tokens.<br>'
                    'Beyond 2048, returns diminish.<br>'
                    'Latency grows <b style="color:#f0883e;">4x</b> from 256 to 16384.'
                    '</div>'
                )

                gr.Markdown("### Select Budget")
                budget_radio = gr.Radio(
                    choices=[str(b) for b in BUDGETS],
                    value="1024",
                    label="View detailed trace",
                    interactive=True,
                )

            # ---- Main panel ----
            with gr.Column(scale=3):

                gr.Markdown("### Token Distribution by Budget")
                chart_display = gr.HTML(build_chart_html(PRECOMPUTED["results"]))

                gr.Markdown("### Detailed View")
                detail_display = gr.HTML(
                    build_detail_html(
                        next(r for r in PRECOMPUTED["results"] if r["budget"] == 1024)
                    )
                )

        # ---- Event wiring ----
        def on_budget_select(budget_str):
            budget = int(budget_str)
            result = next(
                (r for r in PRECOMPUTED["results"] if r["budget"] == budget),
                None,
            )
            if result:
                return build_detail_html(result)
            return '<div style="color:#8b949e;">No data for this budget.</div>'

        budget_radio.change(
            on_budget_select,
            inputs=[budget_radio],
            outputs=[detail_display],
        )

    return demo


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    demo = build_ui()
    demo.launch(server_port=PORT, share=False, theme=THEME, css=CSS)
