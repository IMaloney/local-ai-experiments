import mlx.core as mx

group_size = 64
x = mx.arange(group_size, dtype=mx.float16)
weights = mx.concatenate([x, -x]).reshape(1, 128)
settings = dict(group_size=group_size, bits=4, mode="affine")

packed, scales, biases = mx.quantize(weights, **settings)
restored = mx.dequantize(packed, scales, biases, **settings)
mx.eval(packed, scales, biases, restored)

# Eight 4-bit codes per uint32, starting with the lowest four bits.
words = packed.tolist()[0]
codes = [(word >> shift) & 0b1111 for word in words for shift in range(0, 32, 4)]
inputs = weights.tolist()[0]
outputs = restored.tolist()[0]
scale = scales.tolist()[0]
bias = biases.tolist()[0]

print("One row of 128 FP16 weights, two groups of 64, 4-bit affine")
print("Index  Input  Group  Bits  Code  Bias        Scale  MLX output")
for index in (42, 106):
    group = index // group_size
    code = codes[index]
    print(
        f"{index:5}  {inputs[index]:+5g}  {group:5}  {code:04b}  {code:4}"
        f"  {bias[group]:+4g}  {scale[group]:+11.8f}  {outputs[index]:+10g}"
    )

matches = sum(a == b for a, b in zip(codes[:64], codes[64:], strict=True))
print(f"Matching codes at the same offset: {matches}/64")
print(f"Identical packed words: {words[:8] == words[8:]}")
print(f"Inputs 41, 42, 43: codes {codes[41:44]}, MLX outputs {outputs[41:44]}")
print(f"Bytes: {packed.nbytes} packed + {scales.nbytes} scales + {biases.nbytes} biases")

# video example
assert packed.shape == (1, 16) and packed.dtype == mx.uint32
assert restored.shape == weights.shape == (1, 128)
assert scales.shape == biases.shape == (1, 2)
assert restored.dtype == scales.dtype == biases.dtype == mx.float16
assert (inputs[42], inputs[106]) == (42, -42)
assert bias == [63, -63] and scale == [-4.19921875, 4.19921875]
assert codes[42] == codes[106] == 5
assert matches == 64 and codes[:64] == [round((63 - i) * 15 / 63) for i in range(64)]
assert (outputs[42], outputs[106]) == (42, -42)
assert outputs[41:44] == [42, 42, 42]
assert (packed.nbytes, scales.nbytes, biases.nbytes) == (64, 4, 4)

for index, code in enumerate(codes):
    group = index // group_size
    estimate = bias[group] + scale[group] * code
    assert abs(outputs[index] - estimate) <= 0.03125, (index, outputs[index], estimate)
