# Why does the 8B model have a bigger KV cache?

For one sequence of 32,768 tokens, Qwen3-8B needs **4.83 GB** for its cached keys and values. Qwen3-30B-A3B needs **3.22 GB**. The 8B model stores 50% more data per token when both caches use 16-bit elements.

## Try it

From this folder, run the calculator with Python 3.8 or later. It doesn't download any weights. 

```sh
python3 run.py
```

Compare your results with [output.txt](output.txt). To see the cost of a single token, run `python3 run.py --tokens 1`.

## Count the pairs

Each KV head in each layer stores one key vector and one value vector for each token. Both models use 128 elements per vector. At two bytes per element, one pair takes **2 × 128 × 2 = 512 bytes**.

| Model | Layers × KV heads | Pairs per token | Bytes per token | Bytes at 32,768 tokens |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-8B | 36 × 8 | 288 | 147,456 | 4,831,838,208 |
| Qwen3-30B-A3B | 48 × 4 | 192 | 98,304 | 3,221,225,472 |

The 30B model has 12 more layers, but each layer stores half as many pairs. That leaves the 8B model with 96 extra pairs per token. Multiply those 96 pairs by 512 bytes and 32,768 tokens and you get the 1.61 GB difference.

The calculation counts only the cached K and V tensors. Model weights, unused space reserved by an engine, and other runtime memory are separate. A GB is 1,000,000,000 bytes. In binary units the two caches are 4.5 GiB and 3 GiB.

## Check Qwen’s numbers

Open the published [Qwen3-8B config](https://huggingface.co/Qwen/Qwen3-8B/raw/main/config.json) and [Qwen3-30B-A3B config](https://huggingface.co/Qwen/Qwen3-30B-A3B/raw/main/config.json). Look for `num_hidden_layers`, `num_key_value_heads`, and `head_dim`. Both models have 32 query heads, but those heads share keys and values. Use the dedicated KV head count in the calculation.

To compare all three fields automatically, run the online check. It requests only the two JSON files and exits with an error if a dimension differs.

```sh
python3 run.py --check
```
