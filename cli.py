#!/usr/bin/env python3
"""
Headless CLI tool for Nemotron 3 Super.

Usage:
    python cli.py "your prompt here"
    python cli.py --mode low-effort --budget 1024 "explain quantum computing"
    python cli.py --json "what is 2+2"
    python cli.py --batch prompts.txt --json
    echo "hello" | python cli.py -
"""

import argparse
import json
import os
import sys
import time

from resilience import resilient_client, estimate_cost

# API Configuration (same as main app)
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
MODEL = "private/nvidia/nemotron-3-super-120b-a12b"

# ANSI color codes
GREEN = "\033[32m"
RESET = "\033[0m"


def approximate_tokens(text: str) -> int:
    """Rough token count approximation (~4 chars per token)."""
    return max(1, len(text) // 4)


def build_messages(prompt: str, system_prompt: str = None) -> list:
    """Build the messages list for the chat API."""
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    return messages


def build_extra_body(mode: str, budget: int) -> dict:
    """Build the extra_body dict for reasoning configuration."""
    extra_body = {}
    if mode is not None:
        extra_body["reasoning"] = {"mode": mode}
        if mode == "on" and budget is not None:
            extra_body["reasoning"]["max_tokens"] = budget
    return extra_body if extra_body else {}


def run_streaming(client, messages, model, temperature, top_p, extra_body):
    """Run a streaming request. Returns (reasoning, content, elapsed)."""
    reasoning_parts = []
    content_parts = []
    in_reasoning = False

    start = time.time()
    kwargs = dict(
        model=model,
        messages=messages,
        temperature=temperature,
        top_p=top_p,
        stream=True,
    )
    if extra_body:
        kwargs["extra_body"] = extra_body

    response = client.chat_completions_create(**kwargs)

    for chunk in response:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta

        # Check for reasoning content
        reasoning_text = getattr(delta, "reasoning_content", None)
        if reasoning_text:
            if not in_reasoning:
                sys.stdout.write(GREEN)
                in_reasoning = True
            sys.stdout.write(reasoning_text)
            sys.stdout.flush()
            reasoning_parts.append(reasoning_text)

        # Check for regular content
        if delta.content:
            if in_reasoning:
                sys.stdout.write(RESET)
                in_reasoning = False
            sys.stdout.write(delta.content)
            sys.stdout.flush()
            content_parts.append(delta.content)

    # Reset colors and add newline
    if in_reasoning:
        sys.stdout.write(RESET)
    sys.stdout.write("\n")
    sys.stdout.flush()

    elapsed = time.time() - start
    return "".join(reasoning_parts), "".join(content_parts), elapsed


def run_blocking(client, messages, model, temperature, top_p, extra_body):
    """Run a non-streaming request. Returns (reasoning, content, elapsed)."""
    start = time.time()
    kwargs = dict(
        model=model,
        messages=messages,
        temperature=temperature,
        top_p=top_p,
        stream=False,
    )
    if extra_body:
        kwargs["extra_body"] = extra_body

    response = client.chat_completions_create(**kwargs)

    choice = response.choices[0]
    content = choice.message.content or ""
    reasoning = getattr(choice.message, "reasoning_content", "") or ""

    elapsed = time.time() - start
    return reasoning, content, elapsed


def run_single(client, prompt, args):
    """Run a single prompt and return the result dict."""
    messages = build_messages(prompt, args.system)
    extra_body = build_extra_body(args.mode, args.budget)

    if args.no_stream or args.json_output:
        reasoning, content, elapsed = run_blocking(
            client, messages, MODEL, args.temperature, args.top_p, extra_body
        )
    else:
        reasoning, content, elapsed = run_streaming(
            client, messages, MODEL, args.temperature, args.top_p, extra_body
        )

    # Approximate token counts
    input_text = (args.system or "") + prompt
    input_tokens = approximate_tokens(input_text)
    output_tokens = approximate_tokens(reasoning + content)
    cost = estimate_cost(input_tokens, output_tokens)

    return {
        "prompt": prompt,
        "reasoning": reasoning,
        "content": content,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "elapsed_seconds": round(elapsed, 2),
        "estimated_cost_usd": round(cost, 6),
    }


def print_summary(result):
    """Print token and cost summary to stderr."""
    print(
        f"\n--- {result['input_tokens']} input tokens | "
        f"{result['output_tokens']} output tokens | "
        f"{result['elapsed_seconds']}s | "
        f"~${result['estimated_cost_usd']:.6f} ---",
        file=sys.stderr,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Nemotron 3 Super CLI — headless interface for NVIDIA Nemotron",
        epilog="Example: python cli.py --mode on --budget 4096 'Explain transformers'",
    )
    parser.add_argument(
        "prompt",
        nargs="?",
        default=None,
        help="The prompt to send (use '-' to read from stdin)",
    )
    parser.add_argument(
        "--mode",
        choices=["on", "low-effort", "off"],
        default="on",
        help="Reasoning mode (default: on)",
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=4096,
        help="Reasoning token budget, 256-16384 (default: 4096)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Sampling temperature, 0.0-2.0 (default: 1.0)",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.95,
        help="Top-p sampling, 0.0-1.0 (default: 0.95)",
    )
    parser.add_argument(
        "--system",
        type=str,
        default=None,
        help="Custom system prompt",
    )
    parser.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        help="Output as JSON (includes reasoning, content, tokens, time, cost)",
    )
    parser.add_argument(
        "--no-stream",
        action="store_true",
        help="Disable streaming (wait for full response)",
    )
    parser.add_argument(
        "--batch",
        type=str,
        default=None,
        metavar="FILE",
        help="Read prompts from file (one per line), output JSON array",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Number of retries on transient errors (default: 3)",
    )

    args = parser.parse_args()

    # Validate budget range
    if args.budget < 256 or args.budget > 16384:
        parser.error("--budget must be between 256 and 16384")

    # Validate temperature range
    if args.temperature < 0.0 or args.temperature > 2.0:
        parser.error("--temperature must be between 0.0 and 2.0")

    # Validate top-p range
    if args.top_p < 0.0 or args.top_p > 1.0:
        parser.error("--top-p must be between 0.0 and 1.0")

    # Get API key
    api_key = os.environ.get("NVIDIA_API_KEY")
    if not api_key:
        print("Error: NVIDIA_API_KEY environment variable is not set.", file=sys.stderr)
        sys.exit(1)

    # Create resilient client
    client = resilient_client(
        base_url=NVIDIA_BASE_URL,
        api_key=api_key,
        max_retries=args.max_retries,
    )

    # Batch mode
    if args.batch:
        try:
            with open(args.batch, "r") as f:
                prompts = [line.strip() for line in f if line.strip()]
        except FileNotFoundError:
            print(f"Error: Batch file not found: {args.batch}", file=sys.stderr)
            sys.exit(1)

        if not prompts:
            print("Error: Batch file is empty.", file=sys.stderr)
            sys.exit(1)

        results = []
        for i, prompt in enumerate(prompts, 1):
            print(f"[{i}/{len(prompts)}] Processing: {prompt[:60]}...", file=sys.stderr)
            result = run_single(client, prompt, args)
            results.append(result)

        print(json.dumps(results, indent=2))
        return

    # Single prompt mode
    if args.prompt is None or args.prompt == "-":
        if sys.stdin.isatty() and args.prompt is None:
            parser.error("No prompt provided. Use: python cli.py 'your prompt' or --batch FILE")
        prompt = sys.stdin.read().strip()
        if not prompt:
            parser.error("Empty prompt from stdin")
    else:
        prompt = args.prompt

    result = run_single(client, prompt, args)

    if args.json_output:
        print(json.dumps(result, indent=2))
    else:
        # Summary was already printed during streaming; print for non-stream
        if args.no_stream:
            if result["reasoning"]:
                print(f"{GREEN}{result['reasoning']}{RESET}")
            print(result["content"])
        print_summary(result)


if __name__ == "__main__":
    main()
