"""Launch realism: the 7-day launch timeline and the sanity band.

Both are reported on every ticket and change nothing in the ranking. The
numbers and their sources are in priors.py (LAUNCH TIMELINE AND SANITY BAND).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .priors import DEFAULT_CONFIG, ModelConfig


def launch_day_shares(config: ModelConfig = DEFAULT_CONFIG) -> List[float]:
    """Share of the launch's sales on each day, summing to 1.

    Open cart: the front-loaded shape. Cart close: the last two days take
    ``launch_cart_close_share`` (split by ``launch_cart_close_split``) and the
    earlier days keep their open-cart shape for the rest.
    """
    shares = [float(s) for s in config.launch_day_shares]
    total = sum(shares)
    shares = [s / total for s in shares]
    if not config.launch_cart_close:
        return shares
    head = shares[:-2]
    head_total = sum(head)
    keep = 1.0 - float(config.launch_cart_close_share)
    day_before, last_day = config.launch_cart_close_split
    tail_total = float(day_before) + float(last_day)
    tail = [float(config.launch_cart_close_share) * float(v) / tail_total for v in (day_before, last_day)]
    return [keep * s / head_total for s in head] + tail


def launch_timeline(expected_sales: float, config: ModelConfig = DEFAULT_CONFIG) -> Dict[str, Any]:
    """The ticket's "launch" block: expected sales per day of a 7-day launch."""
    shares = launch_day_shares(config)
    return {
        "days": list(range(1, len(shares) + 1)),
        "expected_sales": [round(expected_sales * s, 4) for s in shares],
        "cart_close_day": len(shares) if config.launch_cart_close else None,
    }


def sanity_band(purchases_per_impression: float, config: ModelConfig = DEFAULT_CONFIG) -> Dict[str, Any]:
    """The ticket's "sanity" block: implied purchases per 1,000 promo impressions and the bounds."""
    return {
        "purchases_per_1000": round(1000.0 * purchases_per_impression, 4),
        "cold_traffic": config.sanity_cold_traffic_per_1000,
        "warm_email": config.sanity_warm_email_per_1000,
    }


def sanity_flag(name: str, sanity: Dict[str, Any]) -> Optional[str]:
    """A warning when a ticket's implied rate falls outside the band, else None."""
    rate = sanity["purchases_per_1000"]
    if rate < sanity["cold_traffic"]:
        return "%s: %.3g purchases per 1,000 promo impressions is below the cold-traffic floor (%g)." % (
            name, rate, sanity["cold_traffic"],
        )
    if rate > sanity["warm_email"]:
        return "%s: %.3g purchases per 1,000 promo impressions is above a warm email list (%g)." % (
            name, rate, sanity["warm_email"],
        )
    return None
