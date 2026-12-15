---
type: Concept
title: Feed-Forward Neural Network
description: The simplest kind of neural network, and the "FFN" sub-layer inside every Transformer block.
tags: [neural-networks, foundations, transformer, ffn, mlp]
status: draft
generated:
  by: claude-opus-5-5
  at: 2026-12-15T15:00:00+00:00
sources:
  - id: illustrated
    title: The Illustrated Transformer
    author: Jay Alammar
    resource: https://jalammar.github.io/illustrated-transformer/
  - id: aiayn
    title: Attention Is All You Need (section 3.3)
    author: Vaswani et al.
    resource: https://arxiv.org/abs/1706.03762
---

# Feed-Forward Neural Network

## Why I needed this

The Illustrated Transformer says each encoder layer is **self-attention + a feed-forward network**.[^illustrated] This note explains the second half.

## One-line definition

A feed-forward network (FFN, also called an **MLP**, multi-layer perceptron) is a function that turns an input list of numbers into an output list of numbers by doing: *multiply by learned weights, add a learned bias, squash with an activation function* — and repeating that a few times. "Feed-forward" just means data flows one way, input to output, with no loops.

## The building block: one neuron

A neuron takes some numbers in and produces **one** number out, in three steps:

1. **Weighted sum**: multiply each input by its own weight and add them up.
2. **Add a bias**: one extra learned number that shifts the result.
3. **Activation**: pass the result through a simple non-linear function.

Worked example with 2 inputs:

| | value |
|---|---|
| inputs `x` | `[2, 3]` |
| weights `w` | `[0.5, 1.0]` |
| bias `b` | `-1` |
| weighted sum + bias `z` | `2*0.5 + 3*1.0 + (-1) = 3` |
| ReLU(`z`) | `max(0, 3) = 3` |

- **Weights** say how much each input matters (and in which direction, positive or negative).
- **Bias** lets the neuron "fire" even when inputs are zero, or stay quiet until inputs are large enough.
- Weights and biases are **parameters**: they are not hand-written, they are *learned* during training. "A 7B model" means 7 billion of these numbers.

## Activation functions (the non-linearity)

The most common one in the original Transformer is **ReLU**: `ReLU(z) = max(0, z)`. Negative becomes 0, positive passes through. E.g. if `z = -1`, `ReLU(z) = 0`.

**Why it is needed:** multiply-and-add is a *linear* operation, and stacking linear operations just gives another linear operation, so a deep network without activations is no more powerful than a single layer. The activation's "bend" is what lets stacked layers represent complicated patterns.

Other activations you will meet: **GELU** (GPT-2, nanoGPT; a smooth ReLU) and **SiLU/SwiGLU** (Llama and most modern models).

## A layer = many neurons = one matrix multiply

A **layer** is many neurons looking at the *same* input, each with its own weights. If the input has 4 numbers and the layer has 8 neurons, there are `4 × 8` weights, which we store as a matrix `W` of shape `(4, 8)`, plus 8 biases.

The whole layer is then one line of maths: `h = activation(x @ W + b)`, where `@` is matrix multiplication.

**Notation:** the number in `W1`, `W2` (and `b1`, `b2`) names the **layer**, not the neuron. `W1` is the whole first layer's weight matrix, every neuron in it, one column each.

A typical FFN is **two layers**: expand to a bigger "hidden" size, apply activation, shrink back:

```python
import numpy as np

x  = np.random.randn(4)        # input: 4 numbers
W1 = np.random.randn(4, 8)     # layer 1 weights: 4 inputs -> 8 neurons
b1 = np.zeros(8)               # layer 1 biases
W2 = np.random.randn(8, 4)     # layer 2 weights: 8 -> back to 4
b2 = np.zeros(4)

h = np.maximum(0, x @ W1 + b1) # layer 1 + ReLU -> shape (8,)
y = h @ W2 + b2                # layer 2 (no activation) -> shape (4,)
```

**Small worked layer** (2 inputs, 3 neurons; each *column* of `W` is one neuron's weights):

```
x = [2, 3]
W = [[0.5,  1.0, 0.0],
     [1.0, -1.0, 2.0]]
b = [-1, 0, 1]
x @ W     = [2*0.5 + 3*1.0,  2*1.0 + 3*(-1),  2*0.0 + 3*2.0] = [4, -1, 6]
x @ W + b = [3, -1, 7]   ->  ReLU  ->  [3, 0, 7]
```

**Counting parameters:** a *weight* is a single number, so it is one parameter. A layer from `n_in` to `n_out` has a `W` of shape `(n_in, n_out)`, so `n_in × n_out` weights, plus `n_out` biases (one per neuron). Each *neuron* (column) holds `n_in` weights, and that is already included in `n_in × n_out`, so don't multiply again.

Python notes: `np` is the NumPy library (fast arrays); `np.random.randn(4, 8)` makes a 4×8 grid of random numbers; `np.maximum(0, ...)` is ReLU applied element-wise; `@` is matrix multiply.

**Shape rule for matrix multiply:** `(a, b) @ (b, c) -> (a, c)`. The inner sizes must match and they disappear; the outer sizes remain. Rows stay rows (tokens), columns become the new feature size.

**Batching for free:** if `x` is instead a matrix of shape `(3, 4)` (3 inputs stacked as rows), the exact same code gives `h` of shape `(3, 8)` and `y` of shape `(3, 4)`. Each row is processed independently, but in one big matrix multiply, which is what GPUs are good at.

# The FFN inside a Transformer

In each encoder (and decoder) layer, the FFN runs **after** self-attention:[^aiayn]

```
token vectors -> self-attention -> (add & norm) -> FFN -> (add & norm) -> next layer
```

`FFN(x) = max(0, x·W1 + b1)·W2 + b2`

- **Sizes** in the original paper: `d_model = 512` in and out, hidden size `d_ff = 2048` (4× wider).
- **Position-wise:** the FFN is applied to **each token's vector separately**, with the **same** weights for every token. Tokens do *not* talk to each other here. That is attention's job.
- **Different per layer:** each of the 6 encoder layers has its own `W1, b1, W2, b2`.
- Mental model: *attention mixes information between tokens; the FFN then thinks about each token on its own.*

**Parameter count per layer** (original sizes): FFN = `512×2048 + 2048 + 2048×512 + 512 ≈ 2.1M`; attention ≈ `1.05M`. So roughly **two-thirds of a Transformer's weights live in FFNs**.

# Why this matters for vLLM

- Because the FFN treats each token independently, tokens from **different requests** can be stacked into one big matrix and pushed through the FFN together. This is part of why continuous batching works well.
- FFN weights are a large share of the GPU memory used by model weights.
- In Llama-style models the FFN is a SwiGLU with three matrices; in vLLM code these appear as `gate_up_proj` and `down_proj`. Mixture-of-Experts (MoE) models replace the single FFN with many "expert" FFNs and route each token to a few of them.

# Questions I asked

- *What is a feed-forward network?* (prompted by the encoder diagram in The Illustrated Transformer)
- *How many parameters in a 512 → 2048 layer?* Pitfall I hit: thinking each weight "has 512 parameters". No: each **neuron** has 512 weights, and each weight is one parameter. Answer: `512 × 2048 + 2048 = 1,050,624`. Whole FFN = `1,050,624 + 1,049,088 = 2,099,712`.
- *What shape is `X @ W1` for 10 tokens?* `X` is `(10, 512)`, `W1` is `(512, 2048)`, so the result is `(10, 2048)`: one 2048-wide hidden vector per token. Pitfall I hit: guessing `(1, 10)`. Use the shape rule above. Parameter count does **not** depend on number of tokens.

[^illustrated]: The Illustrated Transformer, "Encoding" section.
[^aiayn]: Attention Is All You Need, section 3.3 "Position-wise Feed-Forward Networks".
