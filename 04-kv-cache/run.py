"""Calculate the storage for one sequence's cached keys and values."""

import argparse
import json
import sys
from urllib.request import urlopen

# Fields from each model's config.json. Use the KV head count, not the query count.
MODELS = {
    "Qwen3-8B": {"num_hidden_layers": 36, "num_key_value_heads": 8, "head_dim": 128},
    "Qwen3-30B-A3B": {"num_hidden_layers": 48, "num_key_value_heads": 4, "head_dim": 128},
}
BYTES_PER_ELEMENT = 2  # 16 bits, e.g. FP16 or BF16


def check_config(name, expected):
    url = f"https://huggingface.co/Qwen/{name}/raw/main/config.json"
    try:
        with urlopen(url, timeout=10) as response:
            config = json.load(response)
    except (OSError, ValueError) as exc:
        sys.exit(f"Could not check {url} ({exc}). Run without --check for offline use.")
    for field, value in expected.items():
        if config.get(field) != value:
            sys.exit(f"{name} {field} changed from {value} to {config.get(field)!r}.")
    print(f"{name} matches the published dimensions.", file=sys.stderr)


def show_cache(name, config, tokens):
    layers = config["num_hidden_layers"]
    heads = config["num_key_value_heads"]
    width = config["head_dim"]

    pairs = layers * heads
    bytes_per_pair = 2 * width * BYTES_PER_ELEMENT  # one key and one value
    bytes_per_token = pairs * bytes_per_pair
    total = tokens * bytes_per_token

    print(f"\n{name}")
    print(f"  {layers} layers x {heads} KV heads = {pairs} pairs/token")
    print(f"  2 vectors x {width} elements x {BYTES_PER_ELEMENT} bytes = {bytes_per_pair} bytes/pair")
    print(f"  {bytes_per_token:,} bytes/token ({bytes_per_token / 1024:g} KiB)")
    print(f"  {total:,} bytes = {total / 10**9:.2f} GB ({total / 2**30:g} GiB)")
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=32_768, help="cached tokens (default 32768)")
    parser.add_argument("--check", action="store_true", help="verify dimensions on Hugging Face")
    args = parser.parse_args()
    if args.tokens < 1:
        parser.error("--tokens must be a positive integer")
    if args.check:
        for name, config in MODELS.items():
            check_config(name, config)

    print(f"1 sequence | {args.tokens:,} cached tokens | 16 bits per element | K + V only")
    cache_8b, cache_30b = [show_cache(name, cfg, args.tokens) for name, cfg in MODELS.items()]
    gap = cache_8b - cache_30b
    print(f"\nQwen3-8B has a {gap / cache_30b:.0%} larger KV cache ({gap:,} extra bytes).")


if __name__ == "__main__":
    main()
