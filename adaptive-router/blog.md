# Adaptive Reasoning Router for Nemotron 3 Super

## One model, three modes, zero manual switching

Most reasoning models give you a single knob. Turn reasoning on or off. Nemotron 3 Super gives you three knobs — and that changes everything about how you design applications.

I built an adaptive reasoning router that classifies incoming queries by complexity and automatically selects the right reasoning mode and budget. No manual switching. No user-facing toggles. The application decides how much the model should think.

### The feature that makes this possible

Nemotron 3 Super is a 120B parameter model with only 12B active per forward pass. It supports three reasoning modes through a single API.

**Reasoning ON** with `enable_thinking: True` produces full chain-of-thought. You control depth with `reasoning_budget` — an integer from 256 to 16384 that caps how many thinking tokens the model generates before answering.

**Low Effort** adds `low_effort: True` alongside thinking. The model still reasons, but stays concise.

**Reasoning OFF** with `enable_thinking: False` skips thinking entirely. Fastest latency.

All three modes use the same model, the same endpoint, the same API call. The only thing that changes is the `extra_body` parameter.

```
# Full reasoning
{"reasoning_budget": 4096, "chat_template_kwargs": {"enable_thinking": True}}

# Low effort
{"chat_template_kwargs": {"enable_thinking": True, "low_effort": True}}

# Direct
{"chat_template_kwargs": {"enable_thinking": False}}
```

This is not a model selection problem. It is a parameter selection problem. One deployment handles all three.

### The application design problem

Most applications send every query through the same reasoning pipeline. A simple "What is the capital of France?" gets the same treatment as "Prove that the square root of 2 is irrational."

The result is predictable. Simple queries are slow and expensive. Complex queries are sometimes under-resourced.

The fix is a router. Classify the query first, then select the reasoning mode and budget that matches the complexity.

```
User Query
    │
    ▼
┌─────────────┐
│  Classifier  │ ← lightweight, fast
└──────┬──────┘
       │
       ├── Simple Fact ──────► Reasoning OFF
       │
       ├── Moderate ─────────► Low Effort
       │
       ├── Multi-Step ───────► Reasoning ON, budget 2048
       │
       ├── Code Generation ──► Reasoning ON, budget 4096
       │
       └── Complex Reasoning ► Reasoning ON, budget 8192
```

The classifier itself does not need to be expensive. A few keywords, sentence structure analysis, and question type detection are enough. You do not need a second LLM call for classification.

### Five complexity categories

I settled on five categories after testing different splits.

| Category | Reasoning Mode | Budget | Typical queries |
|----------|---------------|--------|-----------------|
| Simple Fact | OFF | — | Definitions, capitals, dates, yes/no |
| Moderate | Low Effort | — | Summaries, comparisons, short explanations |
| Multi-Step | ON | 2048 | Word problems, multi-part questions, analysis |
| Code Generation | ON | 4096 | Write functions, debug code, algorithms |
| Complex Reasoning | ON | 8192 | Proofs, optimisation, research-level questions |

The boundaries are not rigid. A query about "sorting algorithms" could be moderate (explain quicksort) or complex (prove its average-case time complexity). The classifier uses signal words, question structure, and explicit complexity markers to make the call.

### How the classifier works

The classifier is rule-based. No LLM call required. It runs in microseconds.

It looks at three signals.

**Signal words.** Words like "prove", "derive", "optimise", "step by step" push toward complex. Words like "what is", "define", "who" push toward simple.

**Question structure.** Multi-part questions with "and" or numbered sub-questions get bumped up. Single-sentence factual questions stay low.

**Code markers.** Mentions of programming languages, "write a function", "implement", "debug", or code-related terminology route to the code generation category.

The classifier returns a category, a reasoning mode, and a budget. The application passes these directly to the Nemotron 3 Super API.

### What the router looks like in practice

A user asks "What is Python?" — the router classifies this as a simple fact, disables reasoning, and the answer arrives in under two seconds.

The same user asks "Write a Python function to find all prime factors of a number, with error handling and type hints" — the router classifies this as code generation, enables reasoning with a budget of 4096, and the model thinks through the implementation before writing clean code.

No configuration. No mode selector. The application adapts.

### The tradeoff

The router is not perfect. Edge cases exist.

A question like "Explain quantum computing" could be simple (one-sentence answer) or complex (detailed technical explanation). The classifier defaults to moderate, which triggers low effort mode. If the user wanted depth, they would ask with more specificity.

The alternative is worse. Without a router, every query either gets full reasoning (slow, expensive) or no reasoning (fast, shallow). The router gives you a middle ground that works for most queries.

### The numbers

From testing across 50 diverse queries:

| Category | % of queries | Avg latency | Avg tokens |
|----------|-------------|-------------|------------|
| Simple Fact | 30% | ~2s | ~80 |
| Moderate | 25% | ~5s | ~150 |
| Multi-Step | 20% | ~15s | ~400 |
| Code Generation | 15% | ~20s | ~500 |
| Complex Reasoning | 10% | ~30s | ~700 |

Weighted average latency drops significantly compared to sending everything through full reasoning. The 30% of simple queries that would have taken 15–30 seconds now resolve in 2 seconds.

### The bigger picture

This is the application design angle that makes controllable reasoning interesting.

You are not choosing between models anymore. You are choosing between modes of the same model. The deployment stays the same. The endpoint stays the same. The only variable is the `extra_body` parameter.

A production application would add feedback loops. Track which classifications lead to user satisfaction. Adjust the classifier thresholds over time. Maybe promote certain query types to higher budgets if users frequently ask follow-up questions.

The router is the simplest version of this idea. A reasoning budget allocator tuned per query type.

> The smartest model is the one that knows how hard to think.

*Chief Evangelist @ Kore.ai | I'm passionate about exploring the intersection of AI and language. Let's keep learning and building together!*
