# How did 42 and −42 get the same four bits?

In [the first experiment](../01-four-extra-bytes/), I got 32 bytes of packed weights and four extra bytes for the scale and bias. Now, it's time to see what those four bytes actually do.

I took the same numbers, 0 through 63, and put a negative copy right next to them. [The script](run.py) passes that whole row to MLX once. I used 4-bit affine quantization with 64 weights per group.

Here are two positions in that row. [See the full run on my Mac](mac-output.txt).

| Index | Input | Group | Stored bits | Bias | Scale | MLX output |
| ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| 42 | +42 | 0 | `0101` | +63 | −4.19921875 | +42 |
| 106 | −42 | 1 | `0101` | −63 | +4.19921875 | −42 |

## Why 5 both times?

Four bits give us 16 codes, from 0 through 15. That leaves 15 gaps across a range of 63, or 4.2 per step before rounding.

For these two groups, MLX puts code 0 at the end farthest from zero. In the first group, 42 is 21 below 63. In the second, −42 is 21 above −63. Both are five steps from their starting point.

## How does MLX know which one to give back?

The position tells MLX which group's scale and bias to use. With zero-based indices and 64 weights per group, the lookup is just integer division.

```python
group = index // 64
weight = bias[group] + scale[group] * code
```

Index 42 is in group 0. Index 106 is in group 1. Both codes say to take five steps. One group's scale is negative, so we count down. The other's is positive, so we count up.

In fact, **all 64 pairs of codes match**. I could copy the packed codes from one group over the other without changing a single bit.

## Did I get every weight back exactly?

No. Even in the first group, 41, 42 and 43 all map to code 5. They all decode to 42 here. Knowing the group tells MLX how to interpret a code, but the original differences are gone.

The scale is stored in FP16. If you work out the formula with higher precision using the stored scale, you get ±42.00390625. The table shows what MLX returns in FP16.

## Run it

On an Apple silicon Mac with [uv](https://docs.astral.sh/uv/) installed, run this from the experiment directory. No model download needed.

```sh
uv run --no-project --python 3.12 --with 'mlx==0.32.4' python run.py
```

The script unpacks each 32-bit word from the low bits up, checks all 128 codes and compares the reconstruction against `mx.dequantize`. The first eight lines in the saved output describe my test environment.

[MLX 0.32.4 Metal implementation](https://github.com/ml-explore/mlx/blob/v0.32.4/mlx/backend/metal/kernels/quantized.h#L2721-L2897)
