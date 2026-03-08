"""
Reasoning Budget Sweep — Nemotron 3 Super
Runs a fixed hard problem at budgets 256, 512, 1024, 2048, 4096, 8192, 16384.
Captures reasoning tokens, content tokens, latency, and the answer for each.
Saves results to results.json.
"""

import os
import json
import time

from openai import OpenAI

NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
MODEL = "private/nvidia/nemotron-3-super-120b-a12b"
NVIDIA_API_KEY = os.environ.get("NVIDIA_API_KEY", "")

CLIENT = OpenAI(
    base_url=NVIDIA_BASE_URL,
    api_key=NVIDIA_API_KEY,
    default_headers={"NVCF-POLL-SECONDS": "1800"},
)

# Hard math olympiad-style problem
PROBLEM = (
    "Solve this step by step.\n\n"
    "A sequence of positive integers a_1, a_2, a_3, ... is defined by:\n"
    "a_1 = 1\n"
    "a_{n+1} = a_n^2 + a_n + 1 for n >= 1\n\n"
    "Find the last two digits of a_6.\n\n"
    "Show all intermediate values and your full reasoning."
)

BUDGETS = [256, 512, 1024, 2048, 4096, 8192, 16384]


def run_at_budget(budget):
    """Run the problem at a specific reasoning budget."""
    print(f"\n{'='*60}")
    print(f"  Budget: {budget}")
    print(f"{'='*60}")

    t0 = time.time()
    reasoning_acc = ""
    content_acc = ""

    response = CLIENT.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": PROBLEM}],
        max_tokens=8192,
        temperature=1.0,
        top_p=0.95,
        stream=True,
        timeout=1800,
        extra_body={
            "reasoning_budget": budget,
            "chat_template_kwargs": {"enable_thinking": True},
        },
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

    elapsed = time.time() - t0
    reasoning_tokens = len(reasoning_acc.split())
    content_tokens = len(content_acc.split())

    print(f"  Reasoning tokens: {reasoning_tokens}")
    print(f"  Content tokens: {content_tokens}")
    print(f"  Time: {elapsed:.1f}s")
    print(f"  Answer preview: {content_acc[:200]}...")

    return {
        "budget": budget,
        "reasoning_tokens": reasoning_tokens,
        "content_tokens": content_tokens,
        "total_tokens": reasoning_tokens + content_tokens,
        "elapsed_seconds": round(elapsed, 2),
        "reasoning_text": reasoning_acc,
        "content_text": content_acc,
    }


def main():
    print(f"Problem:\n{PROBLEM}")
    print(f"\nRunning sweep across {len(BUDGETS)} budgets...")

    results = []
    for budget in BUDGETS:
        try:
            result = run_at_budget(budget)
            results.append(result)
        except Exception as e:
            print(f"  ERROR at budget {budget}: {e}")
            results.append({
                "budget": budget,
                "error": str(e),
            })

    out_path = os.path.join(os.path.dirname(__file__), "results.json")
    with open(out_path, "w") as f:
        json.dump({
            "problem": PROBLEM,
            "model": MODEL,
            "budgets": BUDGETS,
            "results": results,
        }, f, indent=2)

    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
