"""
NVIDIA Nemotron 3 Super — Mode Comparison (Gradio App, port 7869)

Sends the same prompt to Nemotron 3 Super in all three reasoning modes
simultaneously and displays results side by side for easy comparison.
"""

import os
import time
import html as htmlmod

import gradio as gr
from openai import OpenAI

# ---------------------------------------------------------------------------
# Try to import estimate_cost from resilience module; fall back to inline
# ---------------------------------------------------------------------------

try:
    from resilience import estimate_cost
except ImportError:
    def estimate_cost(input_tokens, output_tokens, model="nemotron"):
        """Simple inline cost estimate (USD). NIM pricing per 1K tokens."""
        return (input_tokens / 1000.0) * 0.0015 + (output_tokens / 1000.0) * 0.006

# ---------------------------------------------------------------------------
# API Configuration
# ---------------------------------------------------------------------------

NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
MODEL = "private/nvidia/nemotron-3-super-120b-a12b"
NVIDIA_API_KEY = os.environ.get("NVIDIA_API_KEY", "")

CLIENT = OpenAI(
    base_url=NVIDIA_BASE_URL,
    api_key=NVIDIA_API_KEY,
    default_headers={"NVCF-POLL-SECONDS": "1800"},
)

PORT = 7869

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
.reasoning-block {
    background: #0d2818;
    border: 1px solid #1a5c2e;
    border-radius: 6px;
    padding: 10px 14px;
    margin-bottom: 10px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82rem;
    line-height: 1.5;
    color: #76b900;
    white-space: pre-wrap;
    max-height: 250px;
    overflow-y: auto;
}
.reasoning-label {
    font-weight: 700;
    font-size: 0.7rem;
    text-transform: uppercase;
    color: #4d7a00;
    margin-bottom: 6px;
    letter-spacing: 0.5px;
}
.mode-header {
    font-size: 1.1rem;
    font-weight: 700;
    padding: 8px 12px;
    border-radius: 6px;
    text-align: center;
    margin-bottom: 10px;
}
.result-content {
    background: #0d1117;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 12px 14px;
    font-size: 0.88rem;
    line-height: 1.6;
    color: #e6edf3;
    min-height: 120px;
    max-height: 400px;
    overflow-y: auto;
    white-space: pre-wrap;
}
.stat-row {
    display: flex;
    justify-content: space-between;
    padding: 3px 0;
    font-size: 0.8rem;
}
.stat-label { color: #8b949e; }
.stat-val { color: #e6edf3; font-family: 'JetBrains Mono', monospace; }
.summary-table {
    width: 100%;
    border-collapse: collapse;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82rem;
    margin-top: 10px;
}
.summary-table th {
    text-align: right;
    padding: 8px 12px;
    color: #8b949e;
    border-bottom: 1px solid #30363d;
}
.summary-table th:first-child { text-align: left; }
.summary-table td {
    padding: 8px 12px;
    text-align: right;
    color: #e6edf3;
    border-bottom: 1px solid #21262d;
}
.summary-table td:first-child { text-align: left; }
.loading-indicator {
    text-align: center;
    padding: 30px;
    color: #76b900;
    font-size: 0.95rem;
}
footer { display: none !important; }
"""

# ---------------------------------------------------------------------------
# Example prompts
# ---------------------------------------------------------------------------

EXAMPLE_PROMPTS = [
    "What is the capital of Japan?",
    "Explain the difference between TCP and UDP.",
    "Solve step by step: If a car travels at 60 mph for 2.5 hours, how far does it go?",
    "Write a Python function to check if a string is a valid palindrome.",
    "Prove that the sum of the first n natural numbers is n(n+1)/2 using mathematical induction.",
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def esc(text):
    return htmlmod.escape(str(text))


def approx_tokens(text):
    """Approximate token count by whitespace splitting."""
    if not text:
        return 0
    return len(text.split())


def build_extra_body(mode, budget):
    """Build the extra_body parameter for the API call."""
    if mode == "OFF":
        return {"chat_template_kwargs": {"enable_thinking": False}}
    elif mode == "Low Effort":
        return {"chat_template_kwargs": {"enable_thinking": True, "low_effort": True}}
    else:  # ON
        body = {"chat_template_kwargs": {"enable_thinking": True}}
        if budget:
            body["reasoning_budget"] = budget
        return body


def call_model(prompt, mode, budget):
    """Call Nemotron 3 Super with the given mode. Returns dict with results.

    Uses streaming to collect the full response.
    """
    extra_body = build_extra_body(mode, budget)
    messages = [{"role": "user", "content": prompt}]

    t0 = time.time()
    reasoning_acc = ""
    content_acc = ""
    error = None

    try:
        response = CLIENT.chat.completions.create(
            model=MODEL,
            messages=messages,
            max_tokens=8192,
            temperature=1.0,
            top_p=0.95,
            stream=True,
            timeout=1800,
            extra_body=extra_body,
        )

        for chunk in response:
            for choice in chunk.choices:
                delta = choice.delta
                reasoning = getattr(delta, "reasoning", None) or getattr(
                    delta, "reasoning_content", None
                )
                if reasoning:
                    reasoning_acc += reasoning
                content = getattr(delta, "content", None)
                if content:
                    content_acc += content

    except Exception as e:
        error = str(e)

    elapsed = time.time() - t0
    r_tokens = approx_tokens(reasoning_acc)
    c_tokens = approx_tokens(content_acc)
    input_tokens = approx_tokens(prompt)
    cost = estimate_cost(input_tokens, r_tokens + c_tokens)

    return {
        "mode": mode,
        "budget": budget,
        "reasoning_text": reasoning_acc,
        "content_text": content_acc,
        "reasoning_tokens": r_tokens,
        "content_tokens": c_tokens,
        "elapsed": elapsed,
        "cost": cost,
        "error": error,
    }


def format_result_html(result):
    """Format a single mode result as HTML."""
    mode = result["mode"]
    mode_colours = {"ON": "#76b900", "Low Effort": "#f0883e", "OFF": "#58a6ff"}
    colour = mode_colours.get(mode, "#8b949e")

    budget_str = f" (budget: {result['budget']})" if result.get("budget") and mode == "ON" else ""
    header = (
        f'<div class="mode-header" style="background:{colour}15; '
        f'color:{colour}; border:1px solid {colour};">'
        f'Reasoning {mode}{budget_str}</div>'
    )

    if result.get("error"):
        content = f'<div class="result-content" style="color:#f85149;">Error: {esc(result["error"])}</div>'
    else:
        parts = []
        if result["reasoning_text"]:
            parts.append(
                '<div class="reasoning-block">'
                '<div class="reasoning-label">Reasoning Trace</div>'
                f'{esc(result["reasoning_text"])}'
                '</div>'
            )
        parts.append(f'<div class="result-content">{esc(result["content_text"])}</div>')
        content = "\n".join(parts)

    stats = (
        f'<div style="margin-top:8px;">'
        f'<div class="stat-row"><span class="stat-label">Reasoning tokens</span>'
        f'<span class="stat-val" style="color:#76b900;">{result["reasoning_tokens"]:,}</span></div>'
        f'<div class="stat-row"><span class="stat-label">Content tokens</span>'
        f'<span class="stat-val" style="color:#58a6ff;">{result["content_tokens"]:,}</span></div>'
        f'<div class="stat-row"><span class="stat-label">Time</span>'
        f'<span class="stat-val">{result["elapsed"]:.1f}s</span></div>'
        f'<div class="stat-row"><span class="stat-label">Est. cost</span>'
        f'<span class="stat-val" style="color:#f0883e;">${result["cost"]:.6f}</span></div>'
        f'</div>'
    )

    return header + content + stats


def format_summary_html(results):
    """Build comparison summary table across all three modes."""
    rows = []
    for r in results:
        mode = r["mode"]
        total_tok = r["reasoning_tokens"] + r["content_tokens"]
        mode_colours = {"ON": "#76b900", "Low Effort": "#f0883e", "OFF": "#58a6ff"}
        mc = mode_colours.get(mode, "#e6edf3")
        rows.append(
            f'<tr>'
            f'<td style="color:{mc}; font-weight:700;">Reasoning {mode}</td>'
            f'<td>{total_tok:,}</td>'
            f'<td>{r["reasoning_tokens"]:,}</td>'
            f'<td>{r["content_tokens"]:,}</td>'
            f'<td>{r["elapsed"]:.1f}s</td>'
            f'<td style="color:#f0883e;">${r["cost"]:.6f}</td>'
            f'</tr>'
        )

    return (
        '<table class="summary-table">'
        '<thead><tr>'
        '<th style="text-align:left;">Mode</th>'
        '<th>Total Tokens</th>'
        '<th>Reasoning</th>'
        '<th>Content</th>'
        '<th>Time</th>'
        '<th>Cost</th>'
        '</tr></thead><tbody>'
        + "\n".join(rows)
        + '</tbody></table>'
    )


# ---------------------------------------------------------------------------
# Main comparison function
# ---------------------------------------------------------------------------


def run_comparison(prompt, budget):
    """Send prompt to all three modes sequentially and return formatted results."""
    if not prompt.strip():
        empty = '<div style="color:#8b949e; text-align:center; padding:20px;">Enter a prompt to compare.</div>'
        return empty, empty, empty, ""

    budget = int(budget)

    # Call sequentially to avoid rate limits
    results = []
    for mode in ["ON", "Low Effort", "OFF"]:
        b = budget if mode == "ON" else None
        result = call_model(prompt, mode, b)
        results.append(result)

    on_html = format_result_html(results[0])
    low_html = format_result_html(results[1])
    off_html = format_result_html(results[2])
    summary = format_summary_html(results)

    return on_html, low_html, off_html, summary


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------


def build_ui():
    with gr.Blocks(title="Mode Comparison — Nemotron 3 Super") as demo:

        # Banner
        gr.HTML(
            '<div class="banner-container">'
            '<div class="banner-title">'
            '<span class="nvidia-badge">NVIDIA</span> Nemotron 3 Super — Mode Comparison'
            '</div>'
            '<div class="banner-subtitle">'
            'Send the same prompt in all three reasoning modes and compare results side by side'
            '</div>'
            '</div>'
        )

        # Input area
        with gr.Row():
            prompt_input = gr.Textbox(
                placeholder="Enter a prompt to compare across all reasoning modes...",
                scale=4,
                show_label=False,
                lines=2,
            )
            with gr.Column(scale=1, min_width=160):
                budget_slider = gr.Slider(
                    minimum=256,
                    maximum=16384,
                    value=8192,
                    step=256,
                    label="Budget (ON mode)",
                )
                compare_btn = gr.Button("Compare All Modes", variant="primary")

        # Loading indicator
        status_html = gr.HTML("")

        # Results — 3 columns
        with gr.Row():
            with gr.Column(scale=1):
                on_result = gr.HTML(
                    '<div style="color:#8b949e; text-align:center; padding:30px;">'
                    'Reasoning ON results will appear here.</div>'
                )
            with gr.Column(scale=1):
                low_result = gr.HTML(
                    '<div style="color:#8b949e; text-align:center; padding:30px;">'
                    'Low Effort results will appear here.</div>'
                )
            with gr.Column(scale=1):
                off_result = gr.HTML(
                    '<div style="color:#8b949e; text-align:center; padding:30px;">'
                    'Reasoning OFF results will appear here.</div>'
                )

        # Summary
        gr.Markdown("### Comparison Summary")
        summary_panel = gr.HTML("")

        # Example prompts
        gr.Markdown("### Example Prompts")
        with gr.Row():
            example_buttons = []
            for text in EXAMPLE_PROMPTS:
                btn = gr.Button(text, variant="secondary", size="sm")
                example_buttons.append(btn)

        # ---- Events ----
        outputs = [on_result, low_result, off_result, summary_panel]

        def show_loading():
            return '<div class="loading-indicator">Running comparison across all three modes... This may take a moment.</div>'

        def clear_loading():
            return ""

        compare_btn.click(
            show_loading, outputs=[status_html]
        ).then(
            run_comparison,
            inputs=[prompt_input, budget_slider],
            outputs=outputs,
        ).then(
            clear_loading, outputs=[status_html]
        )

        # Example buttons
        def make_example_handler(text):
            def handler(budget):
                return run_comparison(text, budget)
            return handler

        for btn, text in zip(example_buttons, EXAMPLE_PROMPTS):
            handler = make_example_handler(text)
            btn.click(
                show_loading, outputs=[status_html]
            ).then(
                handler,
                inputs=[budget_slider],
                outputs=outputs,
            ).then(
                clear_loading, outputs=[status_html]
            )

    return demo


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    demo = build_ui()
    demo.launch(server_port=PORT, share=False, theme=NVIDIA_THEME, css=CSS)
