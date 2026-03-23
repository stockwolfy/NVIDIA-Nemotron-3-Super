"""
Batch Benchmark — Run a prompt suite across all reasoning modes.
Produces a structured JSON report and a Markdown summary.

Usage:
    python batch_benchmark.py
    python batch_benchmark.py --prompts custom_prompts.json --output results/
"""

import os
import sys
import json
import time
import argparse
from datetime import datetime
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from openai import OpenAI

NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
MODEL = "private/nvidia/nemotron-3-super-120b-a12b"
NVIDIA_API_KEY = os.environ.get("NVIDIA_API_KEY", "")

CLIENT = OpenAI(
    base_url=NVIDIA_BASE_URL,
    api_key=NVIDIA_API_KEY,
    default_headers={"NVCF-POLL-SECONDS": "1800"},
)

DEFAULT_PROMPTS = [
    {"id": "simple_fact", "category": "Simple", "prompt": "What is the capital of Japan?"},
    {"id": "explanation", "category": "Moderate", "prompt": "Explain the difference between TCP and UDP in two sentences."},
    {"id": "math", "category": "Multi-Step", "prompt": "A train travels at 60 km/h for 2.5 hours, then 80 km/h for 1.5 hours. What is the total distance? Show your work."},
    {"id": "code", "category": "Code", "prompt": "Write a Python function to find all prime numbers up to n using the Sieve of Eratosthenes."},
    {"id": "reasoning", "category": "Complex", "prompt": "Prove that the sum of the first n odd numbers equals n^2. Use mathematical induction."},
    {"id": "comparison", "category": "Moderate", "prompt": "Compare microservices and monolithic architectures. Give 3 pros and 3 cons of each."},
    {"id": "creative", "category": "Moderate", "prompt": "Write a haiku about artificial intelligence."},
    {"id": "analysis", "category": "Complex", "prompt": "Analyze the time complexity of merge sort. Explain why it's O(n log n) step by step."},
]

MODES = [
    {"name": "Reasoning ON", "extra_body": {"chat_template_kwargs": {"enable_thinking": True}, "reasoning_budget": 8192}},
    {"name": "Low Effort", "extra_body": {"chat_template_kwargs": {"enable_thinking": True, "low_effort": True}}},
    {"name": "Reasoning OFF", "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}},
]


def run_prompt(prompt_text: str, mode: dict) -> dict:
    t0 = time.time()
    reasoning_acc = ""
    content_acc = ""

    try:
        response = CLIENT.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt_text}],
            max_tokens=8192,
            temperature=1.0,
            top_p=0.95,
            stream=True,
            timeout=1800,
            extra_body=mode["extra_body"],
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
            "reasoning_tokens": len(reasoning_acc.split()) if reasoning_acc else 0,
            "content_tokens": len(content_acc.split()) if content_acc else 0,
            "elapsed_seconds": round(elapsed, 2),
            "reasoning_text": reasoning_acc,
            "content_text": content_acc,
            "error": None,
        }
    except Exception as e:
        return {
            "reasoning_tokens": 0, "content_tokens": 0,
            "elapsed_seconds": round(time.time() - t0, 2),
            "reasoning_text": "", "content_text": "",
            "error": str(e),
        }


def run_benchmark(prompts: list[dict], output_dir: str = "benchmark_results"):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    results = []
    total = len(prompts) * len(MODES)
    current = 0

    for prompt_item in prompts:
        prompt_results = {"id": prompt_item["id"], "category": prompt_item["category"],
                          "prompt": prompt_item["prompt"], "modes": {}}
        for mode in MODES:
            current += 1
            print(f"  [{current}/{total}] {prompt_item['id']} | {mode['name']}...")
            result = run_prompt(prompt_item["prompt"], mode)
            prompt_results["modes"][mode["name"]] = result
            if result["error"]:
                print(f"    ERROR: {result['error']}")
            else:
                print(f"    {result['reasoning_tokens']}r + {result['content_tokens']}c tokens in {result['elapsed_seconds']}s")
        results.append(prompt_results)

    # Save JSON
    report = {"model": MODEL, "timestamp": timestamp, "prompts": len(prompts), "results": results}
    json_path = os.path.join(output_dir, f"benchmark_{timestamp}.json")
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)

    # Generate Markdown
    md_lines = [
        f"# Nemotron 3 Super Benchmark Report",
        f"**Date:** {timestamp}",
        f"**Model:** {MODEL}",
        f"**Prompts:** {len(prompts)}",
        "",
        "## Summary",
        "",
        "| Prompt | Category | ON (r/c/s) | Low Effort (r/c/s) | OFF (r/c/s) |",
        "|--------|----------|------------|-------------------|-------------|",
    ]
    for r in results:
        row = f"| {r['id']} | {r['category']}"
        for mode_name in ["Reasoning ON", "Low Effort", "Reasoning OFF"]:
            m = r["modes"].get(mode_name, {})
            if m.get("error"):
                row += f" | ERROR"
            else:
                row += f" | {m['reasoning_tokens']}/{m['content_tokens']}/{m['elapsed_seconds']}s"
        row += " |"
        md_lines.append(row)

    # Totals
    md_lines.extend(["", "## Totals by Mode", ""])
    for mode_name in ["Reasoning ON", "Low Effort", "Reasoning OFF"]:
        total_r = sum(r["modes"].get(mode_name, {}).get("reasoning_tokens", 0) for r in results)
        total_c = sum(r["modes"].get(mode_name, {}).get("content_tokens", 0) for r in results)
        total_t = sum(r["modes"].get(mode_name, {}).get("elapsed_seconds", 0) for r in results)
        md_lines.append(f"- **{mode_name}**: {total_r} reasoning + {total_c} content tokens, {total_t:.1f}s total")

    md_path = os.path.join(output_dir, f"benchmark_{timestamp}.md")
    with open(md_path, "w") as f:
        f.write("\n".join(md_lines))

    print(f"\nResults saved to:\n  {json_path}\n  {md_path}")
    return json_path, md_path


def main():
    parser = argparse.ArgumentParser(description="Batch benchmark for Nemotron 3 Super")
    parser.add_argument("--prompts", type=str, help="Path to custom prompts JSON file")
    parser.add_argument("--output", type=str, default="benchmark_results", help="Output directory")
    args = parser.parse_args()

    if args.prompts:
        with open(args.prompts) as f:
            prompts = json.load(f)
    else:
        prompts = DEFAULT_PROMPTS

    print(f"Running benchmark: {len(prompts)} prompts x {len(MODES)} modes = {len(prompts) * len(MODES)} calls")
    run_benchmark(prompts, args.output)


if __name__ == "__main__":
    main()
