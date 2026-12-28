"""Plan the KV allocation before a local vLLM switch, without loading weights."""
import json
import math
import os
import sys
from pathlib import Path

import yaml

POLICY = Path(__file__).with_name("kv-cache.yaml")
GIB = 1 << 30
STEP = GIB // 4


def positive(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def estimate(config, settings, context):
    """Bytes per sequence. Samples include the engine's hybrid cache layout."""
    sample = settings.get("sample")
    if sample is not None:
        gib = sample["gib"]
        if type(gib) not in (float, int) or not math.isfinite(gib) or gib <= 0:
            raise ValueError("Invalid cache sample")
        return math.ceil(gib * GIB * context / positive(sample["tokens"], "tokens")), True

    if config.get("kv_lora_rank") or config.get("indexer_head_dim") or config.get("dsa"):
        raise ValueError("Special attention layout requires a measured sample")
    count = positive(config["num_hidden_layers"], "layers")
    heads = positive(config["num_attention_heads"], "heads")
    kv_heads = positive(config.get("num_key_value_heads", heads), "KV heads")
    dim = config.get("head_dim")
    if dim is None:
        dim, remainder = divmod(positive(config["hidden_size"], "hidden size"), heads)
        if remainder:
            raise ValueError("Missing head_dim")
    # K and V are normally BF16/FP16, independent of weight quantization.
    width = positive(settings.get("kv_bytes", 2), "kv_bytes")
    per_token = 2 * kv_heads * positive(dim, "head_dim") * width
    layers = config.get("layer_types") or ["full_attention"] * count
    if len(layers) != count:
        raise ValueError("Inconsistent layer count")
    total = 0
    for layer in layers:
        if layer == "full_attention":
            total += context
        elif layer == "sliding_attention":
            # Include a prefill chunk beyond the retained window.
            total += min(context, positive(config["sliding_window"], "window") + 8192)
        elif layer != "linear_attention":
            raise ValueError(f"Unknown attention layout {layer}, provide sample")
    if not total:
        raise ValueError("No KV layers, provide sample")
    return total * per_token, "linear_attention" in layers


def profile(model, policy=None):
    policy = policy or POLICY
    data = yaml.safe_load(policy.read_text())
    override = data["models"].get(model, {})
    settings = {**data["defaults"], **override}
    data_root = Path(os.environ.get(
        "LLM_TOP_VLLM_DATA", "~/vllm")).expanduser()
    default_config = data_root / model / "model" / "config.json"
    configured = settings.get("config")
    if configured is None:
        path = default_config
    else:
        path = Path(configured).expanduser()
        if not path.is_absolute():
            path = data_root / path
    return settings, override, path


def plan(model, context=None, parallel=None, policy=None):
    settings, override, path = profile(model, policy)
    raw = json.loads(path.read_text())
    config = raw.get("text_config", raw)
    length = positive(settings["context"] if context is None else context, "context")
    maximum = config.get("max_position_embeddings")
    if maximum is not None and length > positive(maximum, "max_position_embeddings"):
        if context is not None or "context" in override:
            raise ValueError(f"Context exceeds model maximum {maximum}")
        length = maximum
    slots = positive(settings["parallel"] if parallel is None else parallel, "parallel")
    # vLLM Attention selects FP8 for compressed-tensors KV scales in auto mode.
    quant = raw.get("quantization_config") or config.get("quantization_config") or {}
    scheme = quant.get("kv_cache_scheme") or {}
    if (quant.get("quant_method") == "compressed-tensors"
            and scheme.get("type") == "float" and scheme.get("num_bits") == 8):
        settings.setdefault("kv_bytes", 1)
    per_slot, hybrid = estimate(config, settings, length)
    reserve = settings["reserve_percent"]
    if type(reserve) is not int or reserve < 0:
        raise ValueError("Invalid reserve_percent")
    # Fixed headroom per slot for recurrent states and small-context rounding.
    size = ((per_slot * (100 + reserve) + 99) // 100 + (STEP // 2 if hybrid else 0)) * slots
    size = (size + STEP - 1) // STEP * STEP
    ceiling = positive(settings["ceiling_gib"], "ceiling_gib")
    if size > ceiling * GIB:
        raise ValueError(f"KV estimate {size / GIB:g} GiB exceeds {ceiling} GiB ceiling"
                         " — reduce context or parallelism, or review the budget")
    return length, slots, size


PLAN_ERRORS = (OSError, ValueError, TypeError, KeyError, AttributeError,
               OverflowError, yaml.YAMLError)


def report(models, context=None, parallel=None, machine=False):
    if not machine:
        print(f"{'Model':<27} {'Context':>9} {'Slots':>6} {'KV GiB':>8}")
    failed = not models
    for model in models:
        try:
            length, slots, size = plan(model, context, parallel)
        except PLAN_ERRORS as exc:
            print(f"{model}: {exc}", file=sys.stderr)
            failed = True
            continue
        if machine:
            print(length, slots, size)
        else:
            print(f"{model:<27} {length:>9} {slots:>6} {size / GIB:>8.2f}")
    return int(failed)


if __name__ == "__main__":
    sys.exit(report([sys.argv[1]], machine=True))
