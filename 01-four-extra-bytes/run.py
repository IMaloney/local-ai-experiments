"""Account for all three arrays in one group of 4-bit MLX weights."""

import mlx.core as mx

weights = mx.arange(64, dtype=mx.float16).reshape(1, 64)
codes, scales, biases = mx.quantize(weights, group_size=64, bits=4, mode="affine")
mx.eval(codes, scales, biases)

sizes = codes.nbytes, scales.nbytes, biases.nbytes
total = sum(sizes)
print(f"Packed codes: {codes.nbytes} bytes")
print(f"Scale:        {scales.nbytes} bytes")
print(f"Bias:         {biases.nbytes} bytes")
print(f"Total:        {total} bytes")
print(f"Average:      {8 * total / weights.size:g} bits per weight")
print(f"Overhead:     {(total - codes.nbytes) / codes.nbytes:.1%} over packed codes")
print(f"Scale value:  {scales.item()}")
print(f"Bias value:   {biases.item()}")

assert sizes == (32, 2, 2), sizes
assert scales.dtype == biases.dtype == mx.float16
