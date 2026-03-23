"""
Multi-Model Comparison — Side-by-side responses from different NIM models.
Compares the same prompt across models or reasoning modes.
"""

import os
import sys
import time
import html as htmlmod

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import gradio as gr
from openai import OpenAI
from shared.theme import NVIDIA_THEME, CSS_BASE
from shared.client import get_client, NVIDIA_BASE_URL, NVIDIA_API_KEY
from shared.helpers import esc, approx_token_count, format_reasoning_html

PORT = 7868

NIM_MODELS = {
    "Nemotron 3 Super (120B/12B)": "private/nvidia/nemotron-3-super-120b-a12b",
    "Nemotron Super 49B": "nvidia/nemotron-super-49b-v1",
    "Llama 3.3 70B": "meta/llama-3.3-70b-instruct",
    "Llama 3.1 8B": "meta/llama-3.1-8b-instruct",
    "Mistral Large 2": "mistralai/mistral-large-2-instruct",
}

CLIENT = get_client()

CSS = CSS_BASE + """
.model-result {
    background: #0d1117;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 16px;
    margin: 8px 0;
}
.model-header {
    font-weight: 700;
    color: #76b900;
    font-size: 0.95rem;
    margin-bottom: 8px;
    padding-bottom: 8px;
    border-bottom: 1px solid #21262d;
}
.model-stats {
    font-size: 0.78rem;
    color: #8b949e;
    margin-top: 8px;
    padding-top: 8px;
    border-top: 1px solid #21262d;
    font-family: 'JetBrains Mono', monospace;
}
"""


def query_model(model_id: str, prompt: str, reasoning_mode: str = "OFF",
                reasoning_budget: int = 4096) -> dict:
    """Query a single model and return structured results."""
    t0 = time.time()

    extra_body = {}
    if "nemotron" in model_id.lower() and "super" in model_id.lower():
        if reasoning_mode == "ON":
            extra_body = {"chat_template_kwargs": {"enable_thinking": True}, "reasoning_budget": reasoning_budget}
        elif reasoning_mode == "Low Effort":
            extra_body = {"chat_template_kwargs": {"enable_thinking": True, "low_effort": True}}
        else:
            extra_body = {"chat_template_kwargs": {"enable_thinking": False}}

    reasoning_acc = ""
    content_acc = ""

    try:
        response = CLIENT.chat.completions.create(
            model=model_id,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=4096,
            temperature=1.0,
            top_p=0.95,
            stream=True,
            timeout=300,
            extra_body=extra_body if extra_body else None,
        )

        for chunk in response:
            for choice in chunk.choices:
                delta = choice.delta
                reasoning = getattr(delta, "reasoning", None) or getattr(delta, "reasoning_content", None)
                if reasoning:
                    reasoning_acc += reasoning
                content = getattr(delta, "content", None)
                if content:
                    content_acc += content

        elapsed = time.time() - t0
        return {
            "reasoning": reasoning_acc,
            "content": content_acc,
            "reasoning_tokens": approx_token_count(reasoning_acc),
            "content_tokens": approx_token_count(content_acc),
            "elapsed": round(elapsed, 2),
            "error": None,
        }
    except Exception as e:
        return {"reasoning": "", "content": "", "reasoning_tokens": 0,
                "content_tokens": 0, "elapsed": round(time.time() - t0, 2), "error": str(e)}


def compare(prompt, model_a_name, model_b_name, reasoning_mode, budget):
    """Run the same prompt on two models and display results."""
    if not prompt.strip():
        return "", ""

    model_a_id = NIM_MODELS.get(model_a_name, "")
    model_b_id = NIM_MODELS.get(model_b_name, "")

    result_a = query_model(model_a_id, prompt, reasoning_mode, budget)
    result_b = query_model(model_b_id, prompt, reasoning_mode, budget)

    def format_result(name, r):
        if r["error"]:
            return f'<div class="model-result"><div class="model-header">{esc(name)}</div><div style="color:#f85149;">Error: {esc(r["error"])}</div></div>'
        parts = [f'<div class="model-result"><div class="model-header">{esc(name)}</div>']
        if r["reasoning"]:
            parts.append(format_reasoning_html(r["reasoning"]))
        parts.append(f'<div>{r["content"]}</div>')
        parts.append(
            f'<div class="model-stats">'
            f'Reasoning: {r["reasoning_tokens"]} tokens · '
            f'Content: {r["content_tokens"]} tokens · '
            f'Time: {r["elapsed"]}s</div>'
        )
        parts.append('</div>')
        return "\n".join(parts)

    return format_result(model_a_name, result_a), format_result(model_b_name, result_b)


EXAMPLES = [
    "Explain the difference between TCP and UDP in two sentences.",
    "Write a Python function to check if a number is prime.",
    "What are the pros and cons of microservices vs monoliths?",
    "Solve: If a car travels 240km in 3 hours, what is the speed in m/s?",
]


def build_ui():
    with gr.Blocks(title="Model Comparison — Nemotron 3 Super") as demo:
        gr.HTML(
            '<div class="banner-container">'
            '<div class="banner-title"><span class="nvidia-badge">NVIDIA</span> Model Comparison</div>'
            '<div class="banner-subtitle">Same prompt, different models — side by side</div>'
            '</div>'
        )

        with gr.Row():
            with gr.Column(scale=1, min_width=280):
                model_a = gr.Dropdown(list(NIM_MODELS.keys()), value="Nemotron 3 Super (120B/12B)", label="Model A")
                model_b = gr.Dropdown(list(NIM_MODELS.keys()), value="Llama 3.3 70B", label="Model B")
                reasoning_mode = gr.Radio(["ON", "Low Effort", "OFF"], value="ON", label="Reasoning Mode (Nemotron only)")
                budget = gr.Slider(256, 16384, value=4096, step=256, label="Reasoning Budget")
                gr.Markdown("### Examples")
                example_buttons = [gr.Button(t, variant="secondary", size="sm") for t in EXAMPLES]

            with gr.Column(scale=3):
                prompt_input = gr.Textbox(placeholder="Enter a prompt to compare...", lines=3, label="Prompt")
                compare_btn = gr.Button("Compare", variant="primary")
                with gr.Row():
                    result_a = gr.HTML(label="Model A")
                    result_b = gr.HTML(label="Model B")

        compare_btn.click(compare, [prompt_input, model_a, model_b, reasoning_mode, budget], [result_a, result_b])
        prompt_input.submit(compare, [prompt_input, model_a, model_b, reasoning_mode, budget], [result_a, result_b])
        for btn, text in zip(example_buttons, EXAMPLES):
            btn.click(lambda t=text: t, outputs=[prompt_input]).then(
                compare, [prompt_input, model_a, model_b, reasoning_mode, budget], [result_a, result_b])

    return demo


if __name__ == "__main__":
    demo = build_ui()
    demo.launch(server_port=PORT, share=False, theme=NVIDIA_THEME, css=CSS)
