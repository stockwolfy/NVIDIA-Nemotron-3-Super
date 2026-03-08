# Reasoning Budget Sweep — Nemotron 3 Super

## How much thinking does a model actually need?

Nemotron 3 Super lets you set a `reasoning_budget` per API call. This controls how many thinking tokens the model generates before answering.

The question is practical. More thinking costs more tokens and more time. At what point does additional reasoning stop improving the answer?

### What is reasoning_budget?

When you enable reasoning on Nemotron 3 Super with `enable_thinking: True`, the model generates internal thinking tokens before producing its final answer. The `reasoning_budget` parameter sets an upper limit on how many thinking tokens the model is allowed to generate. You pass it as an integer in `extra_body` alongside the chat template kwargs. A budget of 1024 means the model can use up to 1024 tokens for internal reasoning. The model will not always use the full budget — it stops thinking when it reaches a conclusion. But it will never exceed the cap. Without a budget, reasoning is unconstrained. With a budget, you control the tradeoff between depth of thought and response speed per API call.

I ran the same math olympiad problem at seven budget levels to find out where the sweet spot is.

### The problem

A recursive sequence where each term squares and grows rapidly.

```
a_1 = 1
a_{n+1} = a_n^2 + a_n + 1

Find the last two digits of a_6.
```

The correct answer is **03**. The model needs to compute intermediate values (a_1 through a_5), recognise that modular arithmetic simplifies the final step, and execute the calculation without error.

### The results

| Budget | Reasoning Tokens | Content Tokens | Total Tokens | Time |
|--------|-----------------|----------------|--------------|------|
| 256 | 123 | 156 | 279 | 10.7s |
| 512 | 229 | 196 | 425 | 16.9s |
| 1024 | 355 | 206 | 561 | 22.8s |
| 2048 | 400 | 235 | 635 | 29.2s |
| 4096 | 551 | 186 | 737 | 23.2s |
| 8192 | 508 | 161 | 669 | 37.0s |
| 16384 | 801 | 137 | 938 | 44.7s |

All seven runs produced the correct answer.

### What the data shows

**Reasoning tokens scale with budget, but not linearly.** At budget 256 the model used 123 reasoning tokens. At budget 16384 it used 801. The model does not fill the entire budget — it uses what it needs, bounded by the ceiling you set.

**Content tokens decrease as reasoning increases.** At low budgets (256) the model produced 156 content tokens. At high budgets (16384) it dropped to 137. When the model thinks more internally, it writes less externally. The reasoning handles the heavy lifting, and the final answer becomes more concise.

**Latency grows with budget.** 10.7s at budget 256 versus 44.7s at budget 16384. More than 4x the wall-clock time for the same correct answer.

**The sweet spot is around 1024–2048.** By budget 1024, the model uses 355 reasoning tokens — enough to compute all intermediate values, apply modular arithmetic, and verify the result. The answer is correct, well-structured, and arrives in 22.8s. Beyond 2048, additional reasoning tokens add verification steps and alternative computation methods, but the answer quality plateaus.

**Budget 4096 is an interesting anomaly.** It was faster (23.2s) than budget 2048 (29.2s) despite using more reasoning tokens (551 vs 400). API latency variability aside, this suggests the model found a more efficient reasoning path at that budget level.

### What changes across budgets

At **budget 256**, the model jumps straight to computation. Minimal preamble. It recognises the modular arithmetic shortcut but the reasoning is compressed.

At **budget 512**, the model adds verification steps. It computes both the exact value and the modular arithmetic path, cross-checking the result.

At **budget 1024–2048**, the model adds structured headings, optional verification sections, and more careful intermediate explanations. The answer becomes pedagogical.

At **budget 4096+**, the model double-checks its arithmetic using alternative decomposition methods (for example computing 33673^2 via both (33600+73)^2 and digit-by-digit multiplication). Correct but unnecessary for the final answer.

At **budget 16384**, the model performs a full independent verification using modular arithmetic after computing the exact value, essentially solving the problem twice through different methods. It also presents results in a formatted table.

### The tradeoff

```
Quality
  ^
  |        ●───●───●───●───●
  |      ●
  |    ●
  |
  +──────────────────────────> Budget
  256  512  1024  2048  4096  8192  16384
```

Answer correctness is binary here — all seven runs got it right. But answer quality (structure, verification, clarity) improves sharply from 256 to 1024, then plateaus.

The practical takeaway:

- **Budget 256–512** for simple factual questions where speed matters
- **Budget 1024–2048** for problems requiring multi-step reasoning
- **Budget 4096+** for problems where you want self-verification and alternative solution paths
- **Budget 16384** when you want the model to exhaustively explore the solution space

### The mechanism

The `reasoning_budget` parameter caps the thinking tokens. The model does not blindly fill the budget. It reasons until it reaches a conclusion, then stops.

At low budgets, the model is forced to be economical with its reasoning. It skips verification steps. At high budgets, it has room to double-check, explore alternative approaches, and format results more carefully.

The cost is linear in tokens. The benefit follows a logarithmic curve. There is always a sweet spot — the budget where additional thinking produces diminishing returns.

For this problem, that sweet spot is around **1024**.

> Set the budget to match the problem, not the model's maximum.

### Reproducing this experiment

The sweep script and full results (including complete reasoning traces) are available in the `budget-sweep/` directory.

```python
extra_body = {
    "reasoning_budget": 1024,
    "chat_template_kwargs": {"enable_thinking": True},
}
```

Change the `reasoning_budget` value to control thinking depth. The model, the prompt, and all other parameters remain identical across runs.
