# Where did the four extra bytes come from?

If two 4-bit codes fit in a byte, then why did 64 weights take 36 bytes instead of 32?

I wanted to know how close I’d get if I just divided the number of weights by two to estimate how many bytes they’d take up on my Mac.

[The script](run.py) uses the numbers 0 through 63 as stand-ins for weights. It converts them to FP16, puts them in one group and applies 4-bit affine quantization in MLX 0.32.4. It then counts the bytes in each of the three arrays returned by MLX.

Here’s what I got on my Mac Studio. [See the full output](mac-output.txt).

| Array | What it stores | Bytes |
| --- | --- | ---: |
| Packed codes | 64 four-bit numbers | 32 |
| Scale | One FP16 step size | 2 |
| Bias | One FP16 starting point | 2 |
| **Total** | **One group of 64** | **36** |

All 64 weights share the scale and bias. The four extra bytes add 32 bits across 64 weights, or half a bit per weight. That brings the average to **4.5 bits per weight** for this group.

## Run it

On an Apple silicon Mac with [uv](https://docs.astral.sh/uv/) installed, open a terminal in this directory. No model download needed.

```sh
uv run --no-project --python 3.12 --with 'mlx==0.32.4' python run.py
```

The script checks that the arrays take 32, 2 and 2 bytes and that the scale and bias are FP16. 

I captured my test environment separately in the first eight lines of [mac-output.txt](mac-output.txt). The output from `run.py` starts at `Packed codes`.

## Why does the example count up when the output counts down?

In the video, I picked a starting point of 10 and a step size of 2 to keep the math simple. Take three steps and you get 16, so code 3 represents 16.

In this run, code 0 represents 63 and each step goes **down** by 4.19921875. Either way, the rule is the same.

```text
approximate weight = bias + scale × code
```

## What would that mean for a model?

If 32 billion weights all used this layout, their three arrays would take 18 GB in decimal units. Counting only the codes would give 16 GB.

## Does that mean I could run a 32B model on a Mac with 18 GB of memory?

Probably not comfortably. I'm assuming all 32 billion weights are quantized the same way as the 64 I tested. That puts us at 18 GB before accounting for macOS, the KV cache, other tensors or intermediate computations.

I didn't actually load a 32B model for this experiment. These estimates are based on the 64 weights I tested.

[MLX quantization reference](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.quantize.html)
