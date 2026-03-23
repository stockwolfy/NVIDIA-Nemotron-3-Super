"""Shared NVIDIA Gradio theme and CSS."""

import gradio as gr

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

CSS_BASE = """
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
