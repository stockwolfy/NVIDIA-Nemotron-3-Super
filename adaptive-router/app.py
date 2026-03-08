"""
Adaptive Reasoning Router — Nemotron 3 Super
Classifies incoming queries by complexity and automatically selects
the right reasoning mode and budget. No manual switching.
"""

import os
import re
import time
import html as htmlmod

import gradio as gr
from openai import OpenAI

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
MODEL = "private/nvidia/nemotron-3-super-120b-a12b"
NVIDIA_API_KEY = os.environ.get("NVIDIA_API_KEY", "")

CLIENT = OpenAI(
    base_url=NVIDIA_BASE_URL,
    api_key=NVIDIA_API_KEY,
    default_headers={"NVCF-POLL-SECONDS": "1800"},
)

PORT = 7867

# ---------------------------------------------------------------------------
# Query Classifier
# ---------------------------------------------------------------------------

SIMPLE_PATTERNS = [
    r"\bwhat is\b", r"\bwho is\b", r"\bwho was\b", r"\bdefine\b",
    r"\bwhat does .+ mean\b", r"\bwhat are\b", r"\btrue or false\b",
    r"\byes or no\b", r"\bwhen did\b", r"\bwhen was\b", r"\bwhere is\b",
    r"\bwhere was\b", r"\bhow old\b", r"\bcapital of\b",
    r"\bname the\b", r"\blist the\b",
]

MODERATE_PATTERNS = [
    r"\bexplain\b", r"\bdescribe\b", r"\bsummar", r"\bcompare\b",
    r"\bdifference between\b", r"\badvantages?\b", r"\bdisadvantages?\b",
    r"\bpros and cons\b", r"\boverview\b", r"\bbriefly\b",
    r"\bin (a |one |two |1|2|3) sentences?\b",
]

COMPLEX_PATTERNS = [
    r"\bprove\b", r"\bderive\b", r"\boptimi[sz]e\b", r"\banalys[ei]s\b",
    r"\bstep by step\b", r"\bshow your work\b", r"\bshow all\b",
    r"\bsolve\b.*\bstep\b", r"\bmath(ematic)?\b.*\bproof\b",
    r"\bformal(ly)?\b", r"\brigorous\b", r"\binduction\b",
    r"\brecurrence\b", r"\bconvergence\b",
]

CODE_PATTERNS = [
    r"\bwrite a (function|program|script|class|method)\b",
    r"\bimplement\b", r"\bdebug\b", r"\brefactor\b",
    r"\bcode\b", r"\balgorithm\b", r"\bpython\b", r"\bjavascript\b",
    r"\btypescript\b", r"\bjava\b", r"\brust\b", r"\bsql\b",
    r"\bhtml\b", r"\bcss\b", r"\bapi endpoint\b", r"\bfunction\b.*\breturn\b",
    r"\brecursive\b", r"\bsort(ing)?\b", r"\btravers(e|al)\b",
    r"\bdata structure\b", r"\bcomplexity\b",
]

MULTISTEP_PATTERNS = [
    r"\band\b.*\bthen\b", r"\bfirst\b.*\bthen\b",
    r"\bmulti.?step\b", r"\b\d+\.\s", r"\bword problem\b",
    r"\bcalculate\b", r"\bcompute\b", r"\bhow many\b",
    r"\bhow much\b", r"\btotal\b.*\b(cost|distance|time|price)\b",
    r"\bif\b.*\bthen\b.*\bwhat\b",
]


def classify_query(query):
    """
    Classify a query into one of five complexity categories.
    Returns (category, mode, budget, colour, reason).
    """
    q = query.lower().strip()
    scores = {
        "simple": 0,
        "moderate": 0,
        "multistep": 0,
        "code": 0,
        "complex": 0,
    }
    reasons = []

    # Score each category
    for pattern in SIMPLE_PATTERNS:
        if re.search(pattern, q):
            scores["simple"] += 1
            reasons.append(f"simple signal: '{pattern}'")

    for pattern in MODERATE_PATTERNS:
        if re.search(pattern, q):
            scores["moderate"] += 1
            reasons.append(f"moderate signal: '{pattern}'")

    for pattern in CODE_PATTERNS:
        if re.search(pattern, q):
            scores["code"] += 2
            reasons.append(f"code signal: '{pattern}'")

    for pattern in MULTISTEP_PATTERNS:
        if re.search(pattern, q):
            scores["multistep"] += 1.5
            reasons.append(f"multi-step signal: '{pattern}'")

    for pattern in COMPLEX_PATTERNS:
        if re.search(pattern, q):
            scores["complex"] += 2
            reasons.append(f"complex signal: '{pattern}'")

    # Length heuristic
    word_count = len(q.split())
    if word_count > 50:
        scores["complex"] += 1
        reasons.append(f"long query ({word_count} words)")
    elif word_count > 25:
        scores["multistep"] += 0.5
        reasons.append(f"medium query ({word_count} words)")
    elif word_count < 8:
        scores["simple"] += 0.5
        reasons.append(f"short query ({word_count} words)")

    # Question mark count
    qmarks = q.count("?")
    if qmarks > 1:
        scores["multistep"] += 1
        reasons.append(f"multiple questions ({qmarks})")

    # Pick highest scoring category
    best = max(scores, key=scores.get)

    # If all scores are 0, default to moderate
    if scores[best] == 0:
        best = "moderate"
        reasons.append("no strong signals, defaulting to moderate")

    config = {
        "simple": ("Simple Fact", "OFF", None, "#58a6ff"),
        "moderate": ("Moderate", "Low Effort", None, "#f0883e"),
        "multistep": ("Multi-Step", "ON", 2048, "#d2a8ff"),
        "code": ("Code Generation", "ON", 4096, "#76b900"),
        "complex": ("Complex Reasoning", "ON", 8192, "#f85149"),
    }

    category, mode, budget, colour = config[best]
    return category, mode, budget, colour, reasons, scores


def build_extra_body(mode, budget):
    """Build the extra_body parameter for the API call."""
    if mode == "OFF":
        return {"chat_template_kwargs": {"enable_thinking": False}}
    elif mode == "Low Effort":
        return {"chat_template_kwargs": {"enable_thinking": True, "low_effort": True}}
    else:
        body = {"chat_template_kwargs": {"enable_thinking": True}}
        if budget:
            body["reasoning_budget"] = budget
        return body


# ---------------------------------------------------------------------------
# Theme + CSS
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
.route-badge {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 4px;
    font-weight: 700;
    font-size: 0.85rem;
    font-family: 'JetBrains Mono', monospace;
}
.classifier-panel {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
    line-height: 1.6;
    color: #e6edf3;
    background: #0d1117;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 14px;
    max-height: 300px;
    overflow-y: auto;
}
.score-bar-container {
    display: flex;
    align-items: center;
    margin: 3px 0;
    font-size: 0.78rem;
}
.score-bar-label {
    width: 120px;
    color: #8b949e;
    flex-shrink: 0;
}
.score-bar-track {
    flex: 1;
    background: #21262d;
    border-radius: 3px;
    height: 14px;
    position: relative;
    overflow: hidden;
    margin: 0 8px;
}
.score-bar-fill {
    height: 100%;
    border-radius: 3px;
    transition: width 0.3s;
}
.score-bar-value {
    width: 30px;
    text-align: right;
    color: #e6edf3;
    font-family: 'JetBrains Mono', monospace;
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
    max-height: 200px;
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
.stats-row {
    display: flex;
    justify-content: space-between;
    padding: 4px 0;
    font-size: 0.85rem;
}
.stats-label { color: #8b949e; }
.stats-value { color: #e6edf3; font-family: 'JetBrains Mono', monospace; }
footer { display: none !important; }
"""

# ---------------------------------------------------------------------------
# HTML Helpers
# ---------------------------------------------------------------------------


def esc(text):
    return htmlmod.escape(text)


def route_badge_html(category, colour, mode, budget):
    budget_str = f" · budget {budget}" if budget else ""
    return (
        f'<span class="route-badge" style="background:{colour}20; '
        f'color:{colour}; border:1px solid {colour};">'
        f'{category}</span>'
        f'<span style="color:#8b949e; font-size:0.82rem; margin-left:8px;">'
        f'{mode}{budget_str}</span>'
    )


def scores_html(scores):
    colours = {
        "simple": "#58a6ff",
        "moderate": "#f0883e",
        "multistep": "#d2a8ff",
        "code": "#76b900",
        "complex": "#f85149",
    }
    labels = {
        "simple": "Simple Fact",
        "moderate": "Moderate",
        "multistep": "Multi-Step",
        "code": "Code Gen",
        "complex": "Complex",
    }
    max_score = max(scores.values()) if max(scores.values()) > 0 else 1
    rows = []
    for key in ["simple", "moderate", "multistep", "code", "complex"]:
        pct = (scores[key] / max_score) * 100 if max_score > 0 else 0
        c = colours[key]
        rows.append(
            f'<div class="score-bar-container">'
            f'<span class="score-bar-label">{labels[key]}</span>'
            f'<div class="score-bar-track">'
            f'<div class="score-bar-fill" style="width:{pct:.0f}%; background:{c};"></div>'
            f'</div>'
            f'<span class="score-bar-value" style="color:{c};">{scores[key]:.1f}</span>'
            f'</div>'
        )
    return '<div class="classifier-panel">' + "\n".join(rows) + "</div>"


def signals_html(reasons):
    items = "".join(
        f'<div style="color:#8b949e; font-size:0.78rem; padding:2px 0;">• {esc(r)}</div>'
        for r in reasons[:10]
    )
    return f'<div class="classifier-panel">{items}</div>'


def stats_html(category, mode, budget, reasoning_tokens, content_tokens, elapsed):
    budget_str = str(budget) if budget else "—"
    return (
        f'<div class="stats-row"><span class="stats-label">Category</span>'
        f'<span class="stats-value">{category}</span></div>'
        f'<div class="stats-row"><span class="stats-label">Mode</span>'
        f'<span class="stats-value">{mode}</span></div>'
        f'<div class="stats-row"><span class="stats-label">Budget</span>'
        f'<span class="stats-value">{budget_str}</span></div>'
        f'<div class="stats-row"><span class="stats-label">Reasoning</span>'
        f'<span class="stats-value" style="color:#76b900;">{reasoning_tokens} tokens</span></div>'
        f'<div class="stats-row"><span class="stats-label">Content</span>'
        f'<span class="stats-value" style="color:#58a6ff;">{content_tokens} tokens</span></div>'
        f'<div class="stats-row"><span class="stats-label">Time</span>'
        f'<span class="stats-value">{elapsed:.1f}s</span></div>'
    )


def format_reasoning_html(reasoning_text):
    if not reasoning_text:
        return ""
    return (
        '<div class="reasoning-block">'
        '<div class="reasoning-label">Reasoning Trace</div>'
        f'{esc(reasoning_text)}'
        '</div>'
    )


def format_assistant_message(reasoning_text, content_text):
    parts = []
    if reasoning_text:
        parts.append(format_reasoning_html(reasoning_text))
    if content_text:
        parts.append(content_text)
    return "\n".join(parts) if parts else ""


# ---------------------------------------------------------------------------
# Streaming Chat with Auto-Routing
# ---------------------------------------------------------------------------


def routed_chat(message, history):
    """Classify the query, select mode/budget, stream the response."""
    if not message.strip():
        yield history, "", "", "", stats_html("—", "—", None, 0, 0, 0.0)
        return

    # Step 1 — Classify
    category, mode, budget, colour, reasons, scores = classify_query(message)

    # Update classification displays immediately
    badge = route_badge_html(category, colour, mode, budget)
    scores_panel = scores_html(scores)
    signals_panel = signals_html(reasons)

    history = list(history or [])
    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": f"*Routed to **{category}** → {mode}" + (f", budget {budget}" if budget else "") + "*\n\n"})

    yield (
        history, badge, scores_panel, signals_panel,
        stats_html(category, mode, budget, 0, 0, 0.0),
    )

    # Step 2 — Build API request
    extra_body = build_extra_body(mode, budget)
    t0 = time.time()

    messages = [{"role": "user", "content": message}]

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
    except Exception as e:
        history[-1] = {
            "role": "assistant",
            "content": f"API Error: {str(e)}",
        }
        yield (
            history, badge, scores_panel, signals_panel,
            stats_html(category, mode, budget, 0, 0, time.time() - t0),
        )
        return

    # Step 3 — Stream
    reasoning_acc = ""
    content_acc = ""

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

        display = format_assistant_message(reasoning_acc, content_acc)
        route_prefix = f"*Routed to **{category}** → {mode}" + (f", budget {budget}" if budget else "") + "*\n\n"
        history[-1] = {"role": "assistant", "content": route_prefix + display}

        elapsed = time.time() - t0
        r_tokens = len(reasoning_acc.split()) if reasoning_acc else 0
        c_tokens = len(content_acc.split()) if content_acc else 0

        yield (
            history, badge, scores_panel, signals_panel,
            stats_html(category, mode, budget, r_tokens, c_tokens, elapsed),
        )

    # Final
    elapsed = time.time() - t0
    r_tokens = len(reasoning_acc.split()) if reasoning_acc else 0
    c_tokens = len(content_acc.split()) if content_acc else 0
    display = format_assistant_message(reasoning_acc, content_acc)
    route_prefix = f"*Routed to **{category}** → {mode}" + (f", budget {budget}" if budget else "") + "*\n\n"
    history[-1] = {"role": "assistant", "content": route_prefix + display}

    yield (
        history, badge, scores_panel, signals_panel,
        stats_html(category, mode, budget, r_tokens, c_tokens, elapsed),
    )


# ---------------------------------------------------------------------------
# Preview-only classification (no API call)
# ---------------------------------------------------------------------------


def preview_classification(message):
    """Classify without sending to the API. For testing the router."""
    if not message.strip():
        return "", "", ""
    category, mode, budget, colour, reasons, scores = classify_query(message)
    badge = route_badge_html(category, colour, mode, budget)
    scores_panel = scores_html(scores)
    signals_panel = signals_html(reasons)
    return badge, scores_panel, signals_panel


# ---------------------------------------------------------------------------
# Example queries
# ---------------------------------------------------------------------------

EXAMPLES = [
    "What is the capital of France?",
    "Explain the difference between TCP and UDP briefly.",
    "A train travels 60 km/h for 2 hours, then 80 km/h for 1.5 hours. Calculate the total distance step by step.",
    "Write a Python function to find all prime factors of a number with type hints.",
    "Prove that the square root of 2 is irrational. Show a formal proof by contradiction.",
]


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------


def build_ui():
    with gr.Blocks(title="Adaptive Router — Nemotron 3 Super") as demo:

        # Banner
        gr.HTML(
            '<div class="banner-container">'
            '<div class="banner-title">'
            '<span class="nvidia-badge">NVIDIA</span> Adaptive Reasoning Router'
            '</div>'
            '<div class="banner-subtitle">'
            'Nemotron 3 Super · Auto-classify queries · Select mode + budget per query'
            '</div>'
            '</div>'
        )

        with gr.Row():
            # ---- Sidebar ----
            with gr.Column(scale=1, min_width=300):

                gr.Markdown("### Router Categories")
                gr.HTML(
                    '<div style="font-size:0.82rem; line-height:2.2;">'
                    '<span style="color:#58a6ff;">■</span> <b style="color:#e6edf3;">Simple Fact</b> '
                    '<span style="color:#8b949e;">→ Reasoning OFF</span><br>'
                    '<span style="color:#f0883e;">■</span> <b style="color:#e6edf3;">Moderate</b> '
                    '<span style="color:#8b949e;">→ Low Effort</span><br>'
                    '<span style="color:#d2a8ff;">■</span> <b style="color:#e6edf3;">Multi-Step</b> '
                    '<span style="color:#8b949e;">→ ON, budget 2048</span><br>'
                    '<span style="color:#76b900;">■</span> <b style="color:#e6edf3;">Code Gen</b> '
                    '<span style="color:#8b949e;">→ ON, budget 4096</span><br>'
                    '<span style="color:#f85149;">■</span> <b style="color:#e6edf3;">Complex</b> '
                    '<span style="color:#8b949e;">→ ON, budget 8192</span>'
                    '</div>'
                )

                gr.Markdown("### Classification")
                route_display = gr.HTML(
                    '<span style="color:#8b949e; font-size:0.85rem;">Send a query to see routing.</span>'
                )

                gr.Markdown("### Scores")
                scores_display = gr.HTML("")

                gr.Markdown("### Signals")
                signals_display = gr.HTML("")

                gr.Markdown("### Response Stats")
                stats_display = gr.HTML(stats_html("—", "—", None, 0, 0, 0.0))

                gr.Markdown("### Examples")
                example_buttons = []
                for text in EXAMPLES:
                    btn = gr.Button(text, variant="secondary", size="sm")
                    example_buttons.append(btn)

            # ---- Main panel ----
            with gr.Column(scale=3):

                chatbot = gr.Chatbot(
                    label="Adaptive Router",
                    height=550,
                    sanitize_html=False,
                    render_markdown=True,
                )

                with gr.Row():
                    msg_input = gr.Textbox(
                        placeholder="Ask anything — the router picks the reasoning mode...",
                        scale=4,
                        show_label=False,
                    )
                    send_btn = gr.Button("Send", variant="primary", scale=1)

                with gr.Row():
                    preview_btn = gr.Button("Preview Classification Only", variant="secondary", size="sm")
                    clear_btn = gr.Button("Clear Chat", variant="secondary", size="sm")

        # ---- Events ----
        outputs = [chatbot, route_display, scores_display, signals_display, stats_display]

        send_btn.click(
            routed_chat,
            inputs=[msg_input, chatbot],
            outputs=outputs,
        ).then(lambda: "", outputs=[msg_input])

        msg_input.submit(
            routed_chat,
            inputs=[msg_input, chatbot],
            outputs=outputs,
        ).then(lambda: "", outputs=[msg_input])

        preview_btn.click(
            preview_classification,
            inputs=[msg_input],
            outputs=[route_display, scores_display, signals_display],
        )

        def clear_chat():
            return (
                [],
                '<span style="color:#8b949e; font-size:0.85rem;">Send a query to see routing.</span>',
                "", "",
                stats_html("—", "—", None, 0, 0, 0.0),
            )

        clear_btn.click(clear_chat, outputs=outputs)

        def make_example_handler(text):
            def handler(history):
                yield from routed_chat(text, history)
            return handler

        for btn, text in zip(example_buttons, EXAMPLES):
            handler = make_example_handler(text)
            btn.click(handler, inputs=[chatbot], outputs=outputs)

    return demo


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    demo = build_ui()
    demo.launch(server_port=PORT, share=False, theme=THEME, css=CSS)
