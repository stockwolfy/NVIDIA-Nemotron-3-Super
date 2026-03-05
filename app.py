"""
Nemotron 3 Super — Interactive Gradio Demo
Live interaction with NVIDIA Nemotron 3 Super (120B/12B active) via NIM API.
Supports reasoning modes, budget control, streaming with reasoning trace.
"""

import os
import time
import html

import gradio as gr
from openai import OpenAI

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

PORT = 7864

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful, accurate AI assistant powered by NVIDIA Nemotron 3 Super. "
    "Provide clear, well-structured responses."
)

EXAMPLE_PROMPTS = [
    "What are the three laws of thermodynamics? Explain each briefly.",
    "Write a Python function to find the longest palindromic substring.",
    "Explain quantum computing in two sentences.",
    "Solve step by step: A train travels at 60 km/h for 2.5 hours, then 80 km/h for 1.5 hours. Total distance?",
    "Compare the Mamba and Transformer architectures in a table.",
]

# ---------------------------------------------------------------------------
# Theme (reused from nemotron-terminal-demo)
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
    font-size: 2.55rem;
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
    max-height: 300px;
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
.trace-panel {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82rem;
    line-height: 1.5;
    color: #e6edf3;
    background: #0d1117;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 14px;
    max-height: 400px;
    overflow-y: auto;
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
# Helpers
# ---------------------------------------------------------------------------


def esc(text):
    return html.escape(text)


def format_reasoning_html(reasoning_text):
    """Wrap reasoning text in a styled green block."""
    return (
        '<div class="reasoning-block">'
        '<div class="reasoning-label">Reasoning Trace</div>'
        f'{esc(reasoning_text)}'
        '</div>'
    )


def format_assistant_message(reasoning_text, content_text):
    """Build the full assistant message with optional reasoning block + answer."""
    parts = []
    if reasoning_text:
        parts.append(format_reasoning_html(reasoning_text))
    if content_text:
        parts.append(content_text)
    return "\n".join(parts) if parts else ""


def approx_token_count(text):
    """Approximate token count by whitespace splitting."""
    if not text:
        return 0
    return len(text.split())


def stats_html(reasoning_tokens, content_tokens, elapsed):
    """Build the sidebar stats display."""
    return (
        f'<div class="stats-row"><span class="stats-label">Reasoning</span>'
        f'<span class="stats-value">{reasoning_tokens} tokens</span></div>'
        f'<div class="stats-row"><span class="stats-label">Content</span>'
        f'<span class="stats-value">{content_tokens} tokens</span></div>'
        f'<div class="stats-row"><span class="stats-label">Time</span>'
        f'<span class="stats-value">{elapsed:.1f}s</span></div>'
    )


def trace_html(reasoning_text, reasoning_tokens, content_tokens, elapsed):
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


# ---------------------------------------------------------------------------
# Streaming chat
# ---------------------------------------------------------------------------


def chat_stream(message, history, reasoning_mode, reasoning_budget,
                temperature, top_p, system_prompt):
    """Stream a response from Nemotron 3 Super with reasoning support."""
    if not message.strip():
        yield history, "", stats_html(0, 0, 0.0), ""
        return

    t0 = time.time()

    # Build messages list
    messages = []
    if system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt.strip()})

    # Add conversation history
    for msg in (history or []):
        role = msg.get("role", "")
        content = msg.get("content", "")
        if role in ("user", "assistant"):
            messages.append({"role": role, "content": content})

    messages.append({"role": "user", "content": message})

    # Build extra_body based on reasoning mode
    extra_body = {}
    if reasoning_mode == "ON":
        extra_body["chat_template_kwargs"] = {"enable_thinking": True}
        extra_body["reasoning_budget"] = reasoning_budget
    elif reasoning_mode == "Low Effort":
        extra_body["chat_template_kwargs"] = {
            "enable_thinking": True,
            "low_effort": True,
        }
    else:  # OFF
        extra_body["chat_template_kwargs"] = {"enable_thinking": False}

    # Create streaming request
    try:
        response = CLIENT.chat.completions.create(
            model=MODEL,
            messages=messages,
            max_tokens=8192,
            temperature=temperature,
            top_p=top_p,
            stream=True,
            timeout=1800,
            extra_body=extra_body if extra_body else None,
        )
    except Exception as e:
        error_msg = f"API Error: {str(e)}"
        new_history = list(history or [])
        new_history.append({"role": "user", "content": message})
        new_history.append({"role": "assistant", "content": error_msg})
        elapsed = time.time() - t0
        yield (
            new_history,
            trace_html("", 0, 0, elapsed),
            stats_html(0, 0, elapsed),
            "",
        )
        return

    # Stream and accumulate
    reasoning_acc = ""
    content_acc = ""

    new_history = list(history or [])
    new_history.append({"role": "user", "content": message})
    new_history.append({"role": "assistant", "content": ""})

    for chunk in response:
        for choice in chunk.choices:
            delta = choice.delta

            # Reasoning tokens
            reasoning = getattr(delta, "reasoning", None) or getattr(
                delta, "reasoning_content", None
            )
            if reasoning:
                reasoning_acc += reasoning

            # Content tokens
            content = getattr(delta, "content", None)
            if content:
                content_acc += content

        # Update the assistant message in-place
        display = format_assistant_message(reasoning_acc, content_acc)
        new_history[-1] = {"role": "assistant", "content": display}

        elapsed = time.time() - t0
        r_tokens = approx_token_count(reasoning_acc)
        c_tokens = approx_token_count(content_acc)

        yield (
            new_history,
            trace_html(reasoning_acc, r_tokens, c_tokens, elapsed),
            stats_html(r_tokens, c_tokens, elapsed),
            "",
        )

    # Final yield
    elapsed = time.time() - t0
    r_tokens = approx_token_count(reasoning_acc)
    c_tokens = approx_token_count(content_acc)
    display = format_assistant_message(reasoning_acc, content_acc)
    new_history[-1] = {"role": "assistant", "content": display}

    yield (
        new_history,
        trace_html(reasoning_acc, r_tokens, c_tokens, elapsed),
        stats_html(r_tokens, c_tokens, elapsed),
        "",
    )


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------


def build_ui():
    with gr.Blocks(title="Nemotron 3 Super") as demo:

        # Banner
        gr.HTML(
            '<div class="banner-container">'
            '<div class="banner-title">'
            '<span class="nvidia-badge">NVIDIA</span> Nemotron 3 Super'
            "</div>"
            '<div class="banner-subtitle">'
            "120B Parameters · 12B Active · MoE Hybrid Mamba-Transformer"
            "</div>"
            "</div>"
        )

        with gr.Row():
            # ---- Sidebar ----
            with gr.Column(scale=1, min_width=280):

                gr.Markdown("### Model Specs")
                gr.HTML(
                    '<div style="font-size:0.85rem; color:#8b949e; line-height:1.8;">'
                    '<b style="color:#e6edf3;">Parameters</b> 120B total / 12B active<br>'
                    '<b style="color:#e6edf3;">Architecture</b> MoE Hybrid Mamba-Transformer<br>'
                    '<b style="color:#e6edf3;">Quantisation</b> NVFP4<br>'
                    '<b style="color:#e6edf3;">Features</b> Multi-Token Prediction (MTP)<br>'
                    '<b style="color:#e6edf3;">Reasoning</b> Toggleable chain-of-thought<br>'
                    '<b style="color:#e6edf3;">API</b> NIM (OpenAI-compatible)'
                    "</div>"
                )

                gr.Markdown("### Reasoning Mode")
                reasoning_mode = gr.Radio(
                    choices=["ON", "Low Effort", "OFF"],
                    value="ON",
                    label="Reasoning Mode",
                    interactive=True,
                )

                reasoning_budget = gr.Slider(
                    minimum=256,
                    maximum=16384,
                    value=8192,
                    step=256,
                    label="Reasoning Budget",
                    interactive=True,
                    visible=True,
                )

                gr.Markdown("### Parameters")
                temperature = gr.Slider(
                    minimum=0.0,
                    maximum=2.0,
                    value=1.0,
                    step=0.05,
                    label="Temperature",
                    interactive=True,
                )
                top_p = gr.Slider(
                    minimum=0.0,
                    maximum=1.0,
                    value=0.95,
                    step=0.01,
                    label="Top-P",
                    interactive=True,
                )

                gr.Markdown("### System Prompt")
                system_prompt = gr.Textbox(
                    value=DEFAULT_SYSTEM_PROMPT,
                    lines=3,
                    max_lines=6,
                    show_label=False,
                    interactive=True,
                )

                gr.Markdown("### Response Stats")
                stats_display = gr.HTML(stats_html(0, 0, 0.0))

                gr.Markdown("### Example Prompts")
                example_buttons = []
                for prompt_text in EXAMPLE_PROMPTS:
                    btn = gr.Button(prompt_text, variant="secondary", size="sm")
                    example_buttons.append(btn)

            # ---- Main panel ----
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(
                    label="Nemotron 3 Super",
                    height=550,
                    sanitize_html=False,
                    render_markdown=True,
                )

                with gr.Row():
                    msg_input = gr.Textbox(
                        placeholder="Ask Nemotron 3 Super anything...",
                        scale=4,
                        show_label=False,
                    )
                    send_btn = gr.Button("Send", variant="primary", scale=1)

                clear_btn = gr.Button("Clear Chat", variant="secondary")

                with gr.Accordion("Reasoning Trace", open=False):
                    trace_display = gr.HTML(
                        '<div class="trace-panel">Send a message to see the reasoning trace.</div>'
                    )

        # ---- Toggle budget visibility ----
        def toggle_budget(mode):
            return gr.update(visible=(mode == "ON"))

        reasoning_mode.change(
            toggle_budget,
            inputs=[reasoning_mode],
            outputs=[reasoning_budget],
        )

        # ---- Send handler ----
        send_outputs = [chatbot, trace_display, stats_display, msg_input]

        send_btn.click(
            chat_stream,
            inputs=[
                msg_input, chatbot, reasoning_mode, reasoning_budget,
                temperature, top_p, system_prompt,
            ],
            outputs=send_outputs,
        )

        msg_input.submit(
            chat_stream,
            inputs=[
                msg_input, chatbot, reasoning_mode, reasoning_budget,
                temperature, top_p, system_prompt,
            ],
            outputs=send_outputs,
        )

        # ---- Clear chat ----
        def clear_chat():
            return [], '<div class="trace-panel">Send a message to see the reasoning trace.</div>', stats_html(0, 0, 0.0)

        clear_btn.click(
            clear_chat,
            outputs=[chatbot, trace_display, stats_display],
        )

        # ---- Example prompt buttons ----
        def make_example_handler(prompt_text):
            def handler(history, mode, budget, temp, tp, sys_prompt):
                yield from chat_stream(
                    prompt_text, history, mode, budget, temp, tp, sys_prompt
                )
            return handler

        for btn, prompt_text in zip(example_buttons, EXAMPLE_PROMPTS):
            handler = make_example_handler(prompt_text)
            btn.click(
                handler,
                inputs=[
                    chatbot, reasoning_mode, reasoning_budget,
                    temperature, top_p, system_prompt,
                ],
                outputs=send_outputs,
            )

    return demo


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    demo = build_ui()
    demo.launch(server_port=PORT, share=False, theme=NVIDIA_THEME, css=CSS)
