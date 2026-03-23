"""
Tool Calling Demo — Nemotron 3 Super
Interactive Gradio demo showing function calling with reasoning trace.
"""

import os
import sys
import json
import time
import math
import html as htmlmod

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import gradio as gr
from openai import OpenAI
from shared.theme import NVIDIA_THEME, CSS_BASE
from shared.client import get_client, MODEL
from shared.helpers import esc, approx_token_count

CLIENT = get_client()
PORT = 7865

# ---------------------------------------------------------------------------
# Tool definitions
# ---------------------------------------------------------------------------

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate a mathematical expression. Supports +, -, *, /, **, sqrt, sin, cos, log.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "The math expression to evaluate"}
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"], "description": "Temperature unit"},
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_knowledge",
            "description": "Search a knowledge base for information on a topic.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                },
                "required": ["query"],
            },
        },
    },
]

# Simulated tool implementations
WEATHER_DATA = {
    "new york": {"temp_c": 12, "condition": "Partly cloudy", "humidity": 65},
    "london": {"temp_c": 8, "condition": "Overcast", "humidity": 80},
    "tokyo": {"temp_c": 18, "condition": "Clear", "humidity": 55},
    "paris": {"temp_c": 10, "condition": "Light rain", "humidity": 75},
    "sydney": {"temp_c": 24, "condition": "Sunny", "humidity": 50},
}

KNOWLEDGE_BASE = {
    "nemotron": "Nemotron 3 Super is a 120B parameter MoE model with 12B active parameters. Uses hybrid Mamba-Transformer architecture with controllable reasoning.",
    "moe": "Mixture of Experts (MoE) routes tokens to specialized sub-networks. Only a fraction of parameters are active per forward pass, reducing compute.",
    "mamba": "Mamba is a state-space model architecture enabling linear-time sequence modeling. Efficient for long contexts compared to quadratic attention.",
    "reasoning": "Controllable reasoning lets the model toggle chain-of-thought. ON: full thinking trace. Low Effort: minimal thinking. OFF: direct answer.",
}


def execute_tool(name: str, args: dict) -> str:
    if name == "calculate":
        expr = args.get("expression", "")
        safe_ns = {"__builtins__": {}, "sqrt": math.sqrt, "sin": math.sin,
                    "cos": math.cos, "log": math.log, "pi": math.pi, "e": math.e,
                    "abs": abs, "round": round, "pow": pow}
        try:
            result = eval(expr, safe_ns)
            return json.dumps({"result": result})
        except Exception as e:
            return json.dumps({"error": str(e)})
    elif name == "get_weather":
        city = args.get("city", "").lower()
        unit = args.get("unit", "celsius")
        data = WEATHER_DATA.get(city, {"temp_c": 15, "condition": "Unknown", "humidity": 60})
        temp = data["temp_c"] if unit == "celsius" else round(data["temp_c"] * 9/5 + 32)
        return json.dumps({"city": args.get("city"), "temperature": temp, "unit": unit,
                           "condition": data["condition"], "humidity": data["humidity"]})
    elif name == "search_knowledge":
        query = args.get("query", "").lower()
        for key, value in KNOWLEDGE_BASE.items():
            if key in query:
                return json.dumps({"result": value, "source": "knowledge_base"})
        return json.dumps({"result": "No specific information found.", "source": "knowledge_base"})
    return json.dumps({"error": f"Unknown tool: {name}"})


# ---------------------------------------------------------------------------
# CSS extensions
# ---------------------------------------------------------------------------

CSS = CSS_BASE + """
.tool-call-block {
    background: #1a1f35;
    border: 1px solid #3b4d7a;
    border-radius: 6px;
    padding: 10px 14px;
    margin: 6px 0;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82rem;
    line-height: 1.5;
    color: #58a6ff;
    white-space: pre-wrap;
}
.tool-label {
    font-weight: 700;
    font-size: 0.7rem;
    text-transform: uppercase;
    color: #3b4d7a;
    margin-bottom: 4px;
    letter-spacing: 0.5px;
}
.tool-result-block {
    background: #1a2918;
    border: 1px solid #2a5c1e;
    border-radius: 6px;
    padding: 10px 14px;
    margin: 6px 0;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82rem;
    color: #4ade80;
    white-space: pre-wrap;
}
"""


# ---------------------------------------------------------------------------
# Chat with tool calling
# ---------------------------------------------------------------------------


def tool_chat(message, history, reasoning_mode, reasoning_budget):
    if not message.strip():
        yield history, "", ""
        return

    t0 = time.time()

    extra_body = {}
    if reasoning_mode == "ON":
        extra_body = {"chat_template_kwargs": {"enable_thinking": True}, "reasoning_budget": reasoning_budget}
    elif reasoning_mode == "Low Effort":
        extra_body = {"chat_template_kwargs": {"enable_thinking": True, "low_effort": True}}
    else:
        extra_body = {"chat_template_kwargs": {"enable_thinking": False}}

    messages = [{"role": "user", "content": message}]

    new_history = list(history or [])
    new_history.append({"role": "user", "content": message})
    new_history.append({"role": "assistant", "content": "Thinking..."})
    yield new_history, "", ""

    try:
        response = CLIENT.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
            max_tokens=8192,
            temperature=1.0,
            top_p=0.95,
            stream=True,
            timeout=1800,
            extra_body=extra_body,
        )
    except Exception as e:
        new_history[-1] = {"role": "assistant", "content": f"API Error: {str(e)}"}
        yield new_history, "", ""
        return

    reasoning_acc = ""
    content_acc = ""
    tool_calls_acc = {}
    trace_parts = []

    for chunk in response:
        for choice in chunk.choices:
            delta = choice.delta
            reasoning = getattr(delta, "reasoning", None) or getattr(delta, "reasoning_content", None)
            if reasoning:
                reasoning_acc += reasoning
            content = getattr(delta, "content", None)
            if content:
                content_acc += content
            if hasattr(delta, "tool_calls") and delta.tool_calls:
                for tc in delta.tool_calls:
                    idx = tc.index
                    if idx not in tool_calls_acc:
                        tool_calls_acc[idx] = {"name": "", "arguments": ""}
                    if tc.function.name:
                        tool_calls_acc[idx]["name"] += tc.function.name
                    if tc.function.arguments:
                        tool_calls_acc[idx]["arguments"] += tc.function.arguments

    # Build display with reasoning + tool calls + results
    display_parts = []
    if reasoning_acc:
        display_parts.append(
            '<div class="reasoning-block">'
            '<div class="reasoning-label">Reasoning Trace</div>'
            f'{esc(reasoning_acc)}</div>'
        )
        trace_parts.append(f"[Reasoning] {reasoning_acc}")

    # Execute tool calls
    if tool_calls_acc:
        tool_messages = list(messages)
        for idx in sorted(tool_calls_acc.keys()):
            tc = tool_calls_acc[idx]
            display_parts.append(
                f'<div class="tool-call-block">'
                f'<div class="tool-label">Tool Call: {esc(tc["name"])}</div>'
                f'{esc(tc["arguments"])}</div>'
            )
            trace_parts.append(f"[Tool] {tc['name']}({tc['arguments']})")

            try:
                args = json.loads(tc["arguments"])
            except json.JSONDecodeError:
                args = {}
            result = execute_tool(tc["name"], args)
            display_parts.append(
                f'<div class="tool-result-block">'
                f'<div class="tool-label">Result</div>'
                f'{esc(result)}</div>'
            )
            trace_parts.append(f"[Result] {result}")

            tool_messages.append({"role": "assistant", "tool_calls": [
                {"id": f"call_{idx}", "type": "function", "function": {"name": tc["name"], "arguments": tc["arguments"]}}
            ]})
            tool_messages.append({"role": "tool", "tool_call_id": f"call_{idx}", "content": result})

        # Second call with tool results
        try:
            response2 = CLIENT.chat.completions.create(
                model=MODEL, messages=tool_messages, max_tokens=4096,
                temperature=1.0, top_p=0.95, stream=True, timeout=1800,
                extra_body=extra_body,
            )
            for chunk in response2:
                for choice in chunk.choices:
                    delta = choice.delta
                    c = getattr(delta, "content", None)
                    if c:
                        content_acc += c
        except Exception as e:
            content_acc += f"\n\nError in follow-up: {str(e)}"

    if content_acc:
        display_parts.append(content_acc)

    elapsed = time.time() - t0
    display = "\n".join(display_parts)
    new_history[-1] = {"role": "assistant", "content": display}

    r_tokens = approx_token_count(reasoning_acc)
    c_tokens = approx_token_count(content_acc)
    stats = (
        f'<div class="stats-row"><span class="stats-label">Reasoning</span>'
        f'<span class="stats-value">{r_tokens} tokens</span></div>'
        f'<div class="stats-row"><span class="stats-label">Content</span>'
        f'<span class="stats-value">{c_tokens} tokens</span></div>'
        f'<div class="stats-row"><span class="stats-label">Tool calls</span>'
        f'<span class="stats-value">{len(tool_calls_acc)}</span></div>'
        f'<div class="stats-row"><span class="stats-label">Time</span>'
        f'<span class="stats-value">{elapsed:.1f}s</span></div>'
    )
    trace = '<div class="trace-panel">' + "\n".join(esc(t) for t in trace_parts) + '</div>'

    yield new_history, trace, stats


EXAMPLES = [
    "What is sqrt(144) + 17 * 3?",
    "What's the weather like in Tokyo and Paris?",
    "Tell me about Nemotron's architecture and calculate 2^10",
    "What is the MoE routing mechanism?",
]


def build_ui():
    with gr.Blocks(title="Tool Calling — Nemotron 3 Super") as demo:
        gr.HTML(
            '<div class="banner-container">'
            '<div class="banner-title"><span class="nvidia-badge">NVIDIA</span> Tool Calling Demo</div>'
            '<div class="banner-subtitle">Nemotron 3 Super · Reasoning + Function Calling</div>'
            '</div>'
        )

        with gr.Row():
            with gr.Column(scale=1, min_width=280):
                gr.Markdown("### Available Tools")
                gr.HTML(
                    '<div style="font-size:0.85rem; color:#8b949e; line-height:1.8;">'
                    '<b style="color:#58a6ff;">calculate</b> — math expressions<br>'
                    '<b style="color:#58a6ff;">get_weather</b> — city weather<br>'
                    '<b style="color:#58a6ff;">search_knowledge</b> — knowledge base'
                    '</div>'
                )
                reasoning_mode = gr.Radio(["ON", "Low Effort", "OFF"], value="ON", label="Reasoning Mode")
                reasoning_budget = gr.Slider(256, 16384, value=4096, step=256, label="Reasoning Budget")
                gr.Markdown("### Response Stats")
                stats_display = gr.HTML("")
                gr.Markdown("### Examples")
                example_buttons = [gr.Button(t, variant="secondary", size="sm") for t in EXAMPLES]

            with gr.Column(scale=3):
                chatbot = gr.Chatbot(label="Tool Calling", height=500, sanitize_html=False, render_markdown=True)
                with gr.Row():
                    msg_input = gr.Textbox(placeholder="Ask something that might need a tool...", scale=4, show_label=False)
                    send_btn = gr.Button("Send", variant="primary", scale=1)
                clear_btn = gr.Button("Clear Chat", variant="secondary")
                with gr.Accordion("Execution Trace", open=False):
                    trace_display = gr.HTML('<div class="trace-panel">Send a message to see the trace.</div>')

        outputs = [chatbot, trace_display, stats_display]
        send_btn.click(tool_chat, [msg_input, chatbot, reasoning_mode, reasoning_budget], outputs).then(lambda: "", outputs=[msg_input])
        msg_input.submit(tool_chat, [msg_input, chatbot, reasoning_mode, reasoning_budget], outputs).then(lambda: "", outputs=[msg_input])
        clear_btn.click(lambda: ([], '<div class="trace-panel">Send a message to see the trace.</div>', ""), outputs=outputs)
        for btn, text in zip(example_buttons, EXAMPLES):
            btn.click(lambda h, m=text, rm=None, rb=None: tool_chat(m, h, "ON", 4096),
                      inputs=[chatbot], outputs=outputs)

    return demo


if __name__ == "__main__":
    demo = build_ui()
    demo.launch(server_port=PORT, share=False, theme=NVIDIA_THEME, css=CSS)
