# NVIDIA Nemotron 3 Super

## A reasoning model that lets you control how much it thinks

![NVIDIA Nemotron 3 Super](images/nemotron-3-super-cover.png)

### In short

NVIDIA Nemotron 3 Super is a 120B parameter Large Reasoning Model with only 12B active parameters per forward pass.

The model has 120B parameters in total, but when processing a single token, only 12B of them activate.

The rest stay dormant. That is one forward pass—one token in, 12B parameters used, 108B parameters idle.

You get the knowledge of a 120B model at the compute cost of a 12B model.

The standout feature is controllable reasoning.

Three modes, one model, one API call—you just change the settings.

**Reasoning ON** with enable_thinking: True gives full chain-of-thought.

You control depth with reasoning_budget (256 to 16384 tokens per call).

> The controllable reasoning mechanism is what makes Nemotron 3 Super interesting from an application design perspective.

For complex multi-step problems, set a generous budget. For simpler questions, keep it low.

**Low Effort** mode adds low_effort: True alongside thinking. The model reasons, but stays concise…the middle ground between full reasoning and direct answers.

**Reasoning OFF** with enable_thinking: False bypasses chain-of-thought entirely.

Lowest latency, no reasoning overhead.

You do not need to choose between a fast model and a reasoning model.

One deployment covers all three use cases. The intelligence is in the routing, not just the weights.

Nemotron 3 Super supports OpenAI-compatible function calling with streaming.

![Interactive UI Demo](images/ui-demo.png)
*I created a UI where you can interact with the key features of NVIDIA Nemotron 3 Super. Available via my Github.*

### Three Reasoning Modes

The model's reasoning depth is controlled via `chat_template_kwargs`.

One model, three distinct behaviours.

![Three Reasoning Modes](images/three-modes.png)

You can also set a `reasoning_budget` to precisely control how many thinking tokens the model generates.

```
extra_body = {
"reasoning_budget": 8192,
"chat_template_kwargs": {"enable_thinking": True}
}
```

This gives fine-grained control over the tradeoff between reasoning depth and response latency.

How it looks in practice…

With `reasoning ON`, the model thinks before answering.

The reasoning tokens stream first (visible in green in the notebook), followed by the final response.

Ask it "What is 2+2?" and you get a chain of thought:

> **Okay, the user asked What is 2+2?**

*That's a super basic math question… The answer is definitely 4. But wait, could there be a trick? Like in some contexts (binary, modular arithmetic)? Nah, the question is phrased plainly…*

Then the clean answer:

> **The answer to 2 + 2 is 4.**

![Reasoning ON web UI output](images/reasoning-on.png)
*The web UI allows you to experiment with the model features.*

With `low effort mode`, the same model produces:

> **User asks what is NVIDIA. Provide concise answer.**

Then immediately delivers a direct response. Minimal thinking overhead, fast output.

![Low Effort mode notebook output](images/low-effort.png)

With `reasoning OFF`, no thinking tokens at all. Just the answer.

### Tool Calling

Nemotron 3 Super supports OpenAI-compatible function calling with streaming.

The model reasons about which tool to use, emits `tool_calls` deltas with the function name and arguments, executes locally, then produces the final answer from the tool result.

```
[reasoning] We need to compute 123+456. Use the get_math_answer tool.
[tool#0 name] get_math_answer
[tool#0 args] {"expression": "123+456"}
get_math_answer({'expression': '123+456'}) -> 579
[reasoning] The tool returned 579. Output just 579.
579
```

The full flow…reasoning, tool selection, execution, final answer…streams in a single interaction.

### API Access

> Nemotron 3 Super uses the NVIDIA NIM endpoint with the OpenAI-compatible API.

```python
from openai import OpenAI
client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=os.getenv("NVIDIA_API_KEY"),
)
completion = client.chat.completions.create(
    model="private/nvidia/nemotron-3-super-120b-a12b",
    messages=[{"role": "user", "content": "hello"}],
    temperature=1.0,
    top_p=0.95,
    max_tokens=8192,
    stream=True,
    extra_body={
        "chat_template_kwargs": {"enable_thinking": True}
    },
)
```

Recommended settings: `temperature=1.0`, `top_p=0.95` for all modes.

### Notebook Results

Below are a number of notebook exmaples..

![Reasoning ON notebook results](images/notebook-reasoning-on.png)
*The model emits reasoning tokens (green) before the final answer. This is the full reasoning mode with no budget constraint.*

![Reasoning budget example](images/notebook-reasoning-budget.png)
*A reasoning budget gives the model room to think longer. You should see more reasoning tokens compared to no budget. The budget value limits thinking tokens.*

![Notebook demonstrations](images/notebook-demos.png)
*Bypasses reasoning tokens entirely. Lower latency, no chain-of-thought overhead.*

### The bigger picture

The controllable reasoning mechanism is what makes Nemotron 3 Super interesting from an application design perspective.

You do not need to choose between a fast model and a reasoning model.

One model handles both.

For simple queries, turn reasoning off.

For complex multi-step problems, turn it on with a generous budget. For everything in between, low effort mode finds the middle ground.

The MoE architecture means you get 120B parameters of knowledge with 12B parameters of compute cost. The Mamba layers handle long contexts efficiently.

The Transformer layers handle complex reasoning. The routing layer decides which experts to activate per token.

> Intelligence is in the routing, not just the weights.

### The Architecture

Nemotron 3 Super combines three architectural breakthroughs into a single model.

![MoE Architecture](images/moe-architecture.png)

**Latent Mixture-of-Experts (MoE)**

Traditional dense models activate all parameters for every token.

Nemotron 3 Super routes continuous latent representations to specialised expert networks. 120B total parameters, but only 12B active per forward pass. This drastically reduces latency and memory usage.

**Multi-Token Prediction (MTP)**

Standard LLMs predict one token at a time.

Nemotron 3 Super predicts multiple future tokens simultaneously in a single forward pass.

This results in significantly higher tokens-per-second throughput and allows the model to better plan its reasoning trajectories.

**NVFP4 Pretraining**

The model was pre-trained using NVIDIA's 4-bit floating-point format.

This doubles training throughput and reduces memory bandwidth bottlenecks compared to standard 8-bit formats. Larger dataset, richer training, no loss of gradient precision.

The hybrid Mamba-Transformer design combines:

- Mamba layers for efficient linear-time sequence modelling over long contexts
- Transformer layers for strong attention-based reasoning on complex tasks
- MoE routing for dynamic expert selection based on specialised knowledge
