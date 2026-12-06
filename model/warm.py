"""Warm network: buyers who know the creator, and direct outreach.

Two effects, both switched by ``config.warm_network``:

    warm conversion   conversion x ((1 - s) + s x m), with s the share of reach
                      who know the creator personally and m the warm multiplier
    direct outreach   weighted contacts x the outreach rate at the product's
                      price, times the product's conversion multiplier without
                      price over the in-budget average (simulate.outreach_scales);
                      a separate channel next to the posts

Contacts are weighted by tie strength: close contacts x2, acquaintances x0.5,
contacts given only as ``reachable_contacts`` x1. The outreach rate is 5% up
to $39, 2.5% from $99, log-linear in price between, and 2% for calls.

This module is the hook for the future vouch/trust feature: vouched buyers
would raise the warm share, or carry a multiplier of their own, here. The
numbers and their sources are in priors.py.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional

from .priors import DEFAULT_CONFIG, ModelConfig
from .profile import Profile, WarmNetwork


@dataclass(frozen=True)
class WarmEffect:
    """What the warm network does to one profile's launch."""

    known_personally_share: float
    reachable_contacts: int
    weighted_contacts: float
    conversion_multiplier: float
    applied: bool
    source: str


def weighted_contacts(network: WarmNetwork, config: ModelConfig = DEFAULT_CONFIG) -> float:
    """Contacts weighted by tie strength (close x2, acquaintance x0.5, unspecified x1)."""
    tie = config.outreach_tie_multiplier
    return (
        network.close_contacts * float(tie["close"])
        + network.acquaintance_contacts * float(tie["acquaintance"])
        + network.unspecified_contacts * float(tie["unspecified"])
    )


def outreach_rate(price: float, product_type: Optional[str], config: ModelConfig = DEFAULT_CONFIG) -> float:
    """Share of (tie-weighted) contacts messaged who buy, at this price and format.

    Calls: the call rate at any price. Otherwise the low-price rate up to
    ``outreach_low_price``, the high-price rate from ``outreach_high_price``,
    and log-linear in price (and in the rate) between them.
    """
    if product_type == "meeting":
        return float(config.outreach_rate_call)
    low_price, high_price = float(config.outreach_low_price), float(config.outreach_high_price)
    low_rate, high_rate = float(config.outreach_rate_low_price), float(config.outreach_rate_high_price)
    if price <= low_price:
        return low_rate
    if price >= high_price:
        return high_rate
    t = (math.log(price) - math.log(low_price)) / (math.log(high_price) - math.log(low_price))
    return math.exp(math.log(low_rate) + t * (math.log(high_rate) - math.log(low_rate)))


def outreach_band(price: float, product_type: Optional[str], config: ModelConfig = DEFAULT_CONFIG) -> str:
    """Which outreach rate applies, in words."""
    if product_type == "meeting":
        return "1:1 calls"
    if price <= config.outreach_low_price:
        return "up to $%g" % config.outreach_low_price
    if price >= config.outreach_high_price:
        return "$%g and up" % config.outreach_high_price
    return "between $%g and $%g" % (config.outreach_low_price, config.outreach_high_price)


def warm_effect(profile: Profile, config: ModelConfig = DEFAULT_CONFIG) -> Optional[WarmEffect]:
    """The warm network's effect, or None when the profile has no warm network."""
    network = profile.warm_network
    if network is None:
        return None
    applied = bool(config.warm_network)
    share = network.known_personally_share
    multiplier = (1.0 - share) + share * config.warm_conversion_multiplier
    return WarmEffect(
        known_personally_share=share,
        reachable_contacts=network.reachable_contacts,
        weighted_contacts=weighted_contacts(network, config) if applied else 0.0,
        conversion_multiplier=multiplier if applied else 1.0,
        applied=applied,
        source=network.source,
    )


def has_outreach(profile: Profile, config: ModelConfig = DEFAULT_CONFIG) -> bool:
    """True when direct outreach can produce sales (a warm network with contacts, switched on)."""
    effect = warm_effect(profile, config)
    return effect is not None and effect.weighted_contacts > 0


def warm_conversion_factor(profile: Profile, config: ModelConfig = DEFAULT_CONFIG) -> float:
    """Conversion multiplier from the warm share of reach (1.0 without a warm network)."""
    effect = warm_effect(profile, config)
    return 1.0 if effect is None else effect.conversion_multiplier


def past_outreach_factor(profile: Profile, config: ModelConfig = DEFAULT_CONFIG) -> float:
    """How far past direct-outreach sales move the outreach rate (1.0 without them).

    With past_sales.warm_count sales from warm_asked contacts asked, the rate
    per contact q (the outreach rate at the past average price, or the
    low-price rate, times the tie weighting per contact) gets a Beta update
    worth the prior's pseudo-sales k: (k + warm_count) / (k / q + warm_asked),
    returned as a ratio to q. Every product's outreach is scaled by it.
    """
    past = profile.past_sales
    if past is None or past.warm_count is None or past.warm_asked is None:
        return 1.0
    effect = warm_effect(profile, config)
    if effect is None or effect.weighted_contacts <= 0 or effect.reachable_contacts <= 0:
        return 1.0
    price = float(past.avg_price) if past.avg_price else float(config.outreach_low_price)
    q = outreach_rate(price, None, config) * effect.weighted_contacts / effect.reachable_contacts
    if q <= 0:
        return 1.0
    k = float(config.prior_pseudo_sales)
    return (k + float(past.warm_count)) / (k + float(past.warm_asked) * q)


def outreach_expected_sales(
    profile: Profile,
    config: ModelConfig = DEFAULT_CONFIG,
    price: Optional[float] = None,
    product_type: Optional[str] = None,
) -> float:
    """Expected sales from direct outreach in the launch window, before the product's scale.

    Weighted contacts x the outreach rate at ``price`` and ``product_type``
    (the low-price rate when no price is given), times ``past_outreach_factor``
    when past_sales says how many contacts were asked. 0 without a warm network.
    ``simulate.outreach_scales`` scales it per product.
    """
    effect = warm_effect(profile, config)
    if effect is None:
        return 0.0
    rate = outreach_rate(config.outreach_low_price if price is None else float(price), product_type, config)
    expected = effect.weighted_contacts * rate
    past = profile.past_sales
    if past is not None and past.warm_count is not None:
        expected *= past_outreach_factor(profile, config)
    return expected


def _contacts_text(profile: Profile) -> str:
    network = profile.warm_network
    if network is None:
        return "0 contacts"
    if network.close_contacts or network.acquaintance_contacts:
        parts = ["%d close" % network.close_contacts, "%d acquaintances" % network.acquaintance_contacts]
        if network.unspecified_contacts:
            parts.append("%d unspecified" % network.unspecified_contacts)
        return "%d contacts (%s)" % (network.reachable_contacts, ", ".join(parts))
    return "%d contacts" % network.reachable_contacts


def warm_reason(
    profile: Profile,
    config: ModelConfig = DEFAULT_CONFIG,
    outreach_scale: Optional[float] = None,
    price: Optional[float] = None,
    product_type: Optional[str] = None,
) -> str:
    """One line for the drivers table, with sources and assumptions named."""
    effect = warm_effect(profile, config)
    if effect is None:
        return "No warm network in the profile: no adjustment."
    head = "Warm network: x%.3f (%.0f%% know you personally, %s)." % (
        effect.conversion_multiplier if effect.applied else 1.0,
        100 * effect.known_personally_share,
        _contacts_text(profile),
    )
    if not effect.applied:
        return head + " Switched off."
    at = config.outreach_low_price if price is None else float(price)
    rate = outreach_rate(at, product_type, config)
    sales = outreach_expected_sales(profile, config, at, product_type) * (
        1.0 if outreach_scale is None else outreach_scale
    )
    return (
        "%s Warm buyers are taken to convert at %gx cold ones: EXTRAPOLATED from Schmitt, Skiera and "
        "Van den Bulte 2011 (a bank) and Trusov, Bucklin and Pauwels 2009 (sourced range 1.2 to 1.3x). "
        "Separately, direct outreach adds about %.2f expected sales (%.1f tie-weighted contacts x %.1f%%, "
        "the rate %s, SECONDARY from giving and crowdfunding among friends%s); that channel is not part of "
        "this per-impression rate."
        % (
            head,
            config.warm_conversion_multiplier,
            sales,
            effect.weighted_contacts,
            100 * rate,
            outreach_band(at, product_type, config),
            ""
            if outreach_scale is None
            else ", x%.2f for this product's fit and format against the average in-budget product" % outreach_scale,
        )
    )


def warm_summary(profile: Profile, config: ModelConfig = DEFAULT_CONFIG) -> Optional[Dict[str, Any]]:
    """The warm network block of the report, or None without one."""
    effect = warm_effect(profile, config)
    if effect is None:
        return None
    network = profile.warm_network
    return {
        "known_personally_share": effect.known_personally_share,
        "reachable_contacts": effect.reachable_contacts,
        "close_contacts": network.close_contacts,
        "acquaintance_contacts": network.acquaintance_contacts,
        "weighted_contacts": round(effect.weighted_contacts, 3),
        "tie_multiplier": dict(config.outreach_tie_multiplier),
        "source": effect.source,
        "applied": effect.applied,
        "conversion_multiplier": effect.conversion_multiplier,
        "warm_conversion_multiplier": config.warm_conversion_multiplier,
        "outreach_rates": {
            "up_to_low_price": config.outreach_rate_low_price,
            "from_high_price": config.outreach_rate_high_price,
            "call": config.outreach_rate_call,
            "low_price": config.outreach_low_price,
            "high_price": config.outreach_high_price,
        },
        "note": "The 1.25x warm multiplier is extrapolated from a bank and a social network site. The outreach "
        "rates (5% up to $39, 2.5% from $99, 2% for calls) are SECONDARY analogues from giving and "
        "crowdfunding among friends, not measured for digital products. Each ticket's outreach_expected_sales "
        "is tie-weighted contacts x the rate at its price x its outreach_scale (fit and format against the "
        "in-budget average). Hook for the future vouch/trust feature.",
    }
