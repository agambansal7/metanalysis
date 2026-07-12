"""LLM token-usage accounting and cost estimation."""
from typing import Any, Dict

# Approximate USD per 1M tokens (input, output). Update as pricing changes.
PRICING = {
    "claude-haiku-4-5-20251001": (1.00, 5.00),
    "claude-sonnet-5": (3.00, 15.00),
    "claude-sonnet-4-20250514": (3.00, 15.00),
    "text-embedding-3-small": (0.02, 0.0),
}
_DEFAULT = (3.00, 15.00)


def new_counter() -> Dict[str, int]:
    return {"input": 0, "output": 0, "cache_read": 0, "calls": 0}


def add_usage(counter: Dict[str, int], response) -> None:
    """Accumulate token usage from an Anthropic Messages response into a counter."""
    u = getattr(response, "usage", None)
    if not u:
        return
    counter["input"] += getattr(u, "input_tokens", 0) or 0
    counter["output"] += getattr(u, "output_tokens", 0) or 0
    counter["cache_read"] += getattr(u, "cache_read_input_tokens", 0) or 0
    counter["calls"] += 1


def cost_for(model: str, input_tokens: int, output_tokens: int) -> float:
    pin, pout = PRICING.get(model, _DEFAULT)
    return round(input_tokens / 1e6 * pin + output_tokens / 1e6 * pout, 4)


def record(db, project_id, kind: str, model: str, counter: Dict[str, int]) -> None:
    """Persist a UsageEvent from an accumulated counter."""
    from app.models.database import UsageEvent
    if not counter or counter.get("calls", 0) == 0:
        return
    db.add(UsageEvent(
        project_id=project_id, kind=kind, model=model,
        input_tokens=counter["input"], output_tokens=counter["output"],
        cache_read_tokens=counter["cache_read"],
    ))
    db.commit()


def summarize(events) -> Dict[str, Any]:
    """Aggregate UsageEvent rows into totals + cost, by kind and model."""
    total_in = total_out = total_cache = 0
    total_cost = 0.0
    by_kind: Dict[str, Any] = {}
    for e in events:
        total_in += e.input_tokens or 0
        total_out += e.output_tokens or 0
        total_cache += e.cache_read_tokens or 0
        c = cost_for(e.model or "", e.input_tokens or 0, e.output_tokens or 0)
        total_cost += c
        k = by_kind.setdefault(e.kind or "other",
                               {"input": 0, "output": 0, "cost_usd": 0.0, "calls": 0})
        k["input"] += e.input_tokens or 0
        k["output"] += e.output_tokens or 0
        k["cost_usd"] = round(k["cost_usd"] + c, 4)
        k["calls"] += 1
    return {
        "input_tokens": total_in, "output_tokens": total_out,
        "cache_read_tokens": total_cache, "estimated_cost_usd": round(total_cost, 4),
        "by_kind": by_kind,
    }
