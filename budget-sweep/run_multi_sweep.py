"""
Multi-Problem Reasoning Budget Sweep — Nemotron 3 Super
Reads problems from problems.json and runs each across all 7 budgets.
Saves aggregate results to multi_results.json.
"""

import argparse
import json
import os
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

BUDGETS = [256, 512, 1024, 2048, 4096, 8192, 16384]

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def load_problems(path=None):
    """Load problems from problems.json."""
    if path is None:
        path = os.path.join(SCRIPT_DIR, "problems.json")
    with open(path) as f:
        return json.load(f)


def run_at_budget(prompt, budget):
    """Run a single prompt at a specific reasoning budget."""
    t0 = time.time()
    reasoning_acc = ""
    content_acc = ""

    response = CLIENT.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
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

    return {
        "budget": budget,
        "reasoning_tokens": reasoning_tokens,
        "content_tokens": content_tokens,
        "total_tokens": reasoning_tokens + content_tokens,
        "elapsed_seconds": round(elapsed, 2),
        "reasoning_text": reasoning_acc,
        "content_text": content_acc,
    }


def run_problem_sweep(problem, budgets):
    """Run one problem across all budgets and return results list."""
    pid = problem["id"]
    category = problem["category"]
    print(f"\n{'#'*70}")
    print(f"  Problem: {pid}  |  Category: {category}  |  Difficulty: {problem['difficulty']}")
    print(f"{'#'*70}")

    results = []
    for budget in budgets:
        print(f"\n  {'='*50}")
        print(f"    Budget: {budget}")
        print(f"  {'='*50}")
        try:
            result = run_at_budget(problem["prompt"], budget)
            result["problem_id"] = pid
            result["category"] = category
            print(f"    Reasoning tokens: {result['reasoning_tokens']}")
            print(f"    Content tokens:   {result['content_tokens']}")
            print(f"    Time:             {result['elapsed_seconds']:.1f}s")
            print(f"    Answer preview:   {result['content_text'][:150]}...")
            results.append(result)
        except Exception as e:
            print(f"    ERROR at budget {budget}: {e}")
            results.append({
                "budget": budget,
                "problem_id": pid,
                "category": category,
                "error": str(e),
            })

    return results


def find_sweet_spot(results):
    """Find the budget with the best quality/cost ratio.

    Heuristic: highest content_tokens per reasoning_token,
    preferring budgets where reasoning_tokens < budget (not capped).
    Falls back to the budget with the most content tokens.
    """
    valid = [r for r in results if "error" not in r and r["reasoning_tokens"] > 0]
    if not valid:
        return None

    # Prefer the result with highest content output relative to cost
    best = max(valid, key=lambda r: r["content_tokens"] / max(r["reasoning_tokens"], 1))
    return best["budget"]


def print_summary(problems, sweeps):
    """Print a summary table showing sweet spot per problem category."""
    print(f"\n\n{'='*80}")
    print("  SWEEP SUMMARY")
    print(f"{'='*80}")
    header = f"  {'ID':<20} {'Category':<12} {'Difficulty':<12} {'Sweet Spot':>12}"
    print(header)
    print(f"  {'-'*56}")

    for problem in problems:
        pid = problem["id"]
        category = problem["category"]
        difficulty = problem["difficulty"]
        results = sweeps.get(category, [])
        problem_results = [r for r in results if r.get("problem_id") == pid]
        sweet = find_sweet_spot(problem_results)
        sweet_str = str(sweet) if sweet else "N/A"
        print(f"  {pid:<20} {category:<12} {difficulty:<12} {sweet_str:>12}")

    print(f"{'='*80}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Multi-problem reasoning budget sweep for Nemotron 3 Super"
    )
    parser.add_argument(
        "--problem",
        type=str,
        default=None,
        help="Run only a single problem by its id (e.g. --problem math-olympiad)",
    )
    parser.add_argument(
        "--problems-file",
        type=str,
        default=None,
        help="Path to problems JSON file (default: problems.json in script dir)",
    )
    args = parser.parse_args()

    problems = load_problems(args.problems_file)

    if args.problem:
        matching = [p for p in problems if p["id"] == args.problem]
        if not matching:
            available = [p["id"] for p in problems]
            print(f"Problem '{args.problem}' not found. Available: {available}")
            return
        problems = matching

    print(f"Model: {MODEL}")
    print(f"Budgets: {BUDGETS}")
    print(f"Problems: {len(problems)}")

    all_problems_meta = []
    sweeps = {}

    for problem in problems:
        results = run_problem_sweep(problem, BUDGETS)
        category = problem["category"]

        if category not in sweeps:
            sweeps[category] = []
        sweeps[category].extend(results)

        all_problems_meta.append({
            "id": problem["id"],
            "category": category,
            "difficulty": problem["difficulty"],
            "prompt": problem["prompt"],
            "expected_answer": problem["expected_answer"],
        })

    # Save results
    output = {
        "model": MODEL,
        "budgets": BUDGETS,
        "problems": all_problems_meta,
        "sweeps": sweeps,
    }

    out_path = os.path.join(SCRIPT_DIR, "multi_results.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"\nResults saved to {out_path}")

    # Print summary
    print_summary(all_problems_meta, sweeps)


if __name__ == "__main__":
    main()
