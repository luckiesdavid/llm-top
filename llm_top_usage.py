#!/usr/bin/env python3
"""T3-style token categories and price calculation for newly recorded usage.

Rates in ``CURRENT_PRICE_OVERRIDES`` are USD per million tokens.  The
 calculator uses the same category model as T3 Code: uncached input, cache
read, cache creation (including the one-hour rate), and output.  Reasoning
is a subset of output and is never added a second time.

The older llm-top reference table remains a fallback through
``llm_top_common.price_of``.  It is not mixed with the current overrides.
"""
import datetime as dt
import math
import re
from numbers import Real

try:
    from zoneinfo import ZoneInfo
except ImportError:  # Python 3.8 compatibility
    ZoneInfo = None


USD_TO_EUR = 0.85

# This is the current T3 override set, kept in T3's units and field names.
# An omitted cache-read rate defaults to input; cache creation defaults to
# input as well.  No screenshot reconciliation rates are used here.
CURRENT_PRICE_OVERRIDES = {
    "qwen4:35b-a3b": {
        "inputCostPerMillionTokens": 0.06,
        "outputCostPerMillionTokens": 0.36,
    },
    "qwen3-coder-next:latest": {
        "inputCostPerMillionTokens": 0.12,
        "outputCostPerMillionTokens": 0.8,
    },
    "nemochonk-nano": {
        "inputCostPerMillionTokens": 0.08925,
        "outputCostPerMillionTokens": 0.255,
        "cacheReadCostPerMillionTokens": 0.010625,
    },
}

# Served names which should use another model's rates.  Tag stripping and
# namespace stripping are handled by the candidate lookup below.
MODEL_ALIASES = {
    "qwen4-35b-a3b": "qwen4:35b-a3b",
    "qwen4-satellitedown": "qwen4:35b-a3b",
    "qwen4:35b-a3b-bf16": "qwen4:35b-a3b",
    "qwen3-coder-next": "qwen3-coder-next:latest",
    "qwen3.8-nvfp4": "qwen3.8:27b",
    "qwen2.5-coder-0.5b": "qwen2.5-coder:0.5b",
}

TOTAL_KEYS = (
    "uncachedInputTokens",
    "cachedInputTokens",
    "cacheCreationTokens",
    "outputTokens",
    "reasoningTokens",
)


def _key(value):
    """Normalize a rate/alias key without discarding model variants."""
    return str(value or "").strip().lower().split("[", 1)[0]


def _candidates(name):
    """Yield full, registry-free, bare, and untagged model names."""
    value = _key(name)
    value = re.sub(
        r"^registry\.ollama\.ai/(?:[^/]+/)*", "", value
    )
    value = re.sub(r"^(?:hf\.co|huggingface\.co)/[^/]+/", "", value)
    bare = value.rsplit("/", 1)[-1]
    result = []
    for candidate in (value, bare):
        if candidate and candidate not in result:
            result.append(candidate)
        if candidate.endswith(":latest"):
            untagged = candidate[:-len(":latest")]
            if untagged and untagged not in result:
                result.append(untagged)
    return result


def _alias_map(aliases):
    return {_key(key): _key(value) for key, value in (aliases or {}).items()}


def _alias_match(name, aliases):
    """Return the matched candidate and its alias target."""
    normalized = _alias_map(aliases)
    for candidate in _candidates(name):
        if candidate in normalized:
            return candidate, normalized[candidate]
    return None


def _direct_alias(name, aliases):
    match = _alias_match(name, aliases)
    return match[1] if match is not None else None


def resolve_model(name, aliases=None):
    """Resolve an alias chain, returning None for a cycle.

    Candidate lookup also matches an untagged name such as
    ``qwen3-coder-next`` to an override named ``...:latest``.  When that
    normalization points back to a candidate of the current name, it is not an
    alias cycle.  A literal self-alias is still a cycle.
    """
    aliases = MODEL_ALIASES if aliases is None else aliases
    current = _key(name)
    seen = set()
    for _ in range(len(aliases) + 1):
        match = _alias_match(current, aliases)
        if match is None:
            return current
        matched, target = match
        if target in _candidates(current):
            if matched == current and target == current:
                return None
            return target
        if target in seen:
            return None
        seen.add(current)
        current = target
    return None


def resolve_model_aliases(aliases):
    """Return the acyclic alias chains, as T3's resolver does."""
    resolved = {}
    for alias in aliases or {}:
        target = resolve_model(alias, aliases)
        if target is not None and _key(target) != _key(alias):
            resolved[_key(alias)] = _key(target)
    return resolved


def _override_rates(entry):
    """Convert an override to USD/token rates (T3's internal units)."""
    try:
        input_rate = float(entry["inputCostPerMillionTokens"]) / 1000000
        output_rate = float(entry["outputCostPerMillionTokens"]) / 1000000
    except (KeyError, TypeError, ValueError):
        return None
    if not all(math.isfinite(value) and value >= 0
               for value in (input_rate, output_rate)):
        return None
    cache_read = float(entry.get(
        "cacheReadCostPerMillionTokens",
        entry["inputCostPerMillionTokens"],
    )) / 1000000
    cache_write = float(entry.get(
        "cacheWriteCostPerMillionTokens",
        entry.get(
            "cacheCreationCostPerMillionTokens",
            entry["inputCostPerMillionTokens"],
        ),
    )) / 1000000
    cache_write_1h = float(entry.get(
        "cacheWrite1hCostPerMillionTokens",
        entry.get("cacheCreation1hCostPerMillionTokens", cache_write * 1000000),
    )) / 1000000
    values = (cache_read, cache_write, cache_write_1h)
    if not all(math.isfinite(value) and value >= 0 for value in values):
        return None
    return {
        "input": input_rate,
        "cacheRead": cache_read,
        "cacheWrite": cache_write,
        "cacheWrite1h": cache_write_1h,
        "output": output_rate,
        "source": "current override",
    }


def _legacy_rates(model):
    """Use llm-top's old EUR reference table only as a fallback.

    Import lazily so this module can also be used on its own.  Converting
    EUR/M to USD/token and back preserves the old fallback values exactly.
    """
    import llm_top_common as common

    prices = common.price_of(model)
    if prices is None:
        return None
    cached = common.cached_price_of(model)
    input_rate = prices[0] / USD_TO_EUR / 1000000
    output_rate = prices[1] / USD_TO_EUR / 1000000
    cache_read = (cached if cached is not None else prices[0]) / USD_TO_EUR / 1000000
    return {
        "input": input_rate,
        "cacheRead": cache_read,
        "cacheWrite": input_rate,
        "cacheWrite1h": input_rate,
        "output": output_rate,
        "source": "legacy reference",
    }


def rates_for_model(model, overrides=None, aliases=None):
    """Return current override rates first, then the legacy fallback."""
    overrides = CURRENT_PRICE_OVERRIDES if overrides is None else overrides
    aliases = MODEL_ALIASES if aliases is None else aliases
    canonical = resolve_model(model, aliases)
    if canonical is None:
        return None
    normalized_overrides = {_key(key): value for key, value in overrides.items()}
    for candidate in _candidates(canonical) + _candidates(model):
        entry = normalized_overrides.get(candidate)
        if entry is not None:
            rates = _override_rates(entry)
            if rates is not None:
                return rates
    return _legacy_rates(canonical if canonical else model)


def empty_totals():
    """Return an empty T3 category totals mapping."""
    return {key: 0 for key in TOTAL_KEYS}


def normalize_totals(totals):
    """Validate and truncate token counts without inventing missing values."""
    if not isinstance(totals, dict):
        return None
    result = {}
    for key in TOTAL_KEYS:
        value = totals.get(key, 0)
        if value is None:
            value = 0
        if isinstance(value, bool) or not isinstance(value, Real):
            return None
        if not math.isfinite(value) or value < 0:
            return None
        result[key] = int(value)
    if result["reasoningTokens"] > result["outputTokens"]:
        return None
    return result


def cost_by_category(totals, rates, cache_creation_1h=0):
    """Return USD costs for input, cache read/write, and output.

    ``rates`` contains USD per token.  The one-hour cache creation count is
    clamped to the total cache creation count, matching T3's calculation.
    """
    totals = normalize_totals(totals)
    if totals is None or rates is None:
        return None
    if isinstance(cache_creation_1h, bool) or not isinstance(cache_creation_1h, Real):
        return None
    if not math.isfinite(cache_creation_1h) or cache_creation_1h < 0:
        return None
    one_hour = min(int(cache_creation_1h), totals["cacheCreationTokens"])
    return {
        "input": totals["uncachedInputTokens"] * rates["input"],
        "cacheRead": totals["cachedInputTokens"] * rates["cacheRead"],
        "cacheWrite": (
            (totals["cacheCreationTokens"] - one_hour) * rates["cacheWrite"]
            + one_hour * rates["cacheWrite1h"]
        ),
        "output": totals["outputTokens"] * rates["output"],
    }


def _reported_cost(record):
    value = record.get("reportedCostUsd")
    if (isinstance(value, Real) and not isinstance(value, bool)
            and math.isfinite(value) and value >= 0):
        return float(value)
    return None


def _result(cost_usd, source, category, cache_savings=0.0, unpriced_tokens=0):
    category_eur = None
    if category is not None:
        category_eur = {key: value * USD_TO_EUR for key, value in category.items()}
    return {
        "costUsd": cost_usd,
        "costEur": cost_usd * USD_TO_EUR,
        "costSource": source,
        "categoryCostUsd": category,
        "categoryCostEur": category_eur,
        "cacheSavingsUsd": cache_savings,
        "unpricedTokens": unpriced_tokens,
    }


def price_record(record, overrides=None, aliases=None):
    """Price one T3-shaped record and label its cost source.

    A provider-reported cost is retained when no model rate exists.  If both
    a rate and a reported cost exist, category amounts are scaled to the
    reported total, just as in T3.  Otherwise an unpriced record has zero
    calculated cost and its processed tokens are reported separately.
    """
    if not isinstance(record, dict):
        return _result(0.0, "unpriced", None)
    totals = normalize_totals(record.get("totals", {}))
    reported = _reported_cost(record)
    rates = rates_for_model(record.get("model", ""), overrides, aliases)
    if totals is None:
        if reported is not None:
            return _result(reported, "providerReported", None)
        return _result(0.0, "unpriced", None)
    processed = sum(totals[key] for key in TOTAL_KEYS if key != "reasoningTokens")
    if rates is None:
        if reported is not None:
            return _result(reported, "providerReported", None)
        return _result(0.0, "unpriced", None, unpriced_tokens=processed)
    category = cost_by_category(
        totals, rates, record.get("cacheCreation1hTokens", 0)
    )
    if category is None:
        if reported is not None:
            return _result(reported, "providerReported", None)
        return _result(0.0, "unpriced", None, unpriced_tokens=processed)
    calculated = sum(category.values())
    cache_savings = totals["cachedInputTokens"] * (
        rates["input"] - rates["cacheRead"]
    )
    if reported is not None:
        if calculated <= 0:
            return _result(reported, "providerReported", None, cache_savings)
        scale = reported / calculated
        category = {key: value * scale for key, value in category.items()}
        return _result(reported, "providerReported", category, cache_savings)
    return _result(calculated, "modelPriced", category, cache_savings)


def price_prompt_generation(model, prompt, generation, cached_prompt=0):
    """Price llm-top's prompt/cached-prompt/generation counters in EUR."""
    values = (prompt, generation, cached_prompt)
    if any(isinstance(value, bool) or not isinstance(value, Real)
           or not math.isfinite(value) or value < 0 for value in values):
        return None
    if cached_prompt > prompt:
        return None
    totals = empty_totals()
    totals["uncachedInputTokens"] = prompt - cached_prompt
    totals["cachedInputTokens"] = cached_prompt
    totals["outputTokens"] = generation
    return price_record({"model": model, "totals": totals})


def eur_rates_for_model(model):
    """Return current EUR/M input/output rates for display."""
    rates = rates_for_model(model)
    if rates is None:
        return None
    return (
        rates["input"] * 1000000 * USD_TO_EUR,
        rates["output"] * 1000000 * USD_TO_EUR,
    )


def keeps_usage_record(model_filter, record):
    """Apply T3 include/exclude selectors to a record before aliasing."""
    if model_filter is None:
        return True
    if not isinstance(record, dict):
        return False
    model = str(record.get("model") or "").strip()
    provider = record.get("provider")

    def matches(selector):
        return (
            isinstance(selector, dict)
            and selector.get("model") == model
            and (
                selector.get("provider") is None
                or selector.get("provider") == provider
            )
        )

    include = model_filter.get("include")
    exclude = model_filter.get("exclude")
    included = any(matches(item) for item in include) if include is not None else True
    excluded = any(matches(item) for item in exclude) if exclude is not None else False
    return included and not excluded


def canonical_model_filter(model_filter):
    """Canonicalize selectors for stable comparison and serialization."""
    if model_filter is None:
        return None

    def selectors(values):
        if values is None:
            return None
        unique = {
            (item.get("provider"), item.get("model")): item
            for item in values
        }
        return sorted(
            unique.values(), key=lambda item: (item.get("provider") or "", item.get("model") or "")
        )

    result = {}
    included = selectors(model_filter.get("include"))
    excluded = selectors(model_filter.get("exclude"))
    if included is not None:
        result["include"] = included
    if excluded:
        result["exclude"] = excluded
    return result or None


def day_for_timestamp(timestamp_ms, time_zone="Europe/Berlin"):
    """Return a calendar day in the requested zone, or None if invalid."""
    if (isinstance(timestamp_ms, bool) or not isinstance(timestamp_ms, Real)
            or not math.isfinite(timestamp_ms)
            or abs(timestamp_ms) > 864000000000000):
        return None
    try:
        if time_zone is None:
            value = dt.datetime.fromtimestamp(timestamp_ms / 1000)
        else:
            if ZoneInfo is None:
                if _key(time_zone) not in ("utc", "etc/utc"):
                    raise ValueError("zoneinfo is required")
                zone = dt.timezone.utc
            else:
                zone = ZoneInfo(time_zone)
            value = dt.datetime.fromtimestamp(timestamp_ms / 1000, tz=zone)
        return value.date().isoformat()
    except (OverflowError, OSError, ValueError):
        return None


def usage_timestamp_filter(
        since_day=None, until_day=None, since_time_ms=None, until_time_ms=None,
        time_zone="Europe/Berlin"):
    """Return T3's inclusive-day or half-open exact-time window predicate."""
    exact = since_time_ms is not None and until_time_ms is not None
    if exact:
        return lambda timestamp: (
            isinstance(timestamp, Real) and not isinstance(timestamp, bool)
            and math.isfinite(timestamp)
            and since_time_ms <= timestamp < until_time_ms
        )
    return lambda timestamp: (
        day_for_timestamp(timestamp, time_zone) is not None
        and (since_day is None or day_for_timestamp(timestamp, time_zone) >= since_day)
        and (until_day is None or day_for_timestamp(timestamp, time_zone) <= until_day)
    )
