"""Warm network: buyers who know the creator, and direct outreach.

Two effects, both switched by ``config.warm_network``:

    warm conversion   conversion x ((1 - s) + s x m), with s the share of reach
                      who know the creator personally and m the warm multiplier
    direct outreach   reachable_contacts x outreach rate expected sales for the
                      average in-budget product, scaled per product by its
                      conversion multiplier (simulate.outreach_scales); a
                      separate channel next to the posts

This module is the hook for the future vouch/trust feature: vouched buyers
would raise the warm share, or carry a multiplier of their own, here. The
numbers and their sources are in priors.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

from .priors import DEFAULT_CONFIG, ModelConfig
from .profile import Profile


@dataclass(frozen=True)
class WarmEffect:
    """What the warm network does to one profile's launch."""

    known_personally_share: float
    reachable_contacts: int
    conversion_multiplier: float
    outreach_expected_sales: float
    applied: bool
    source: str


def warm_effect(profile: Profile, config: ModelConfig = DEFAULT_CONFIG) -> Optional[WarmEffect]:
    """The warm network's effect, or None when the profile has no warm network."""
    network = profile.warm_network
    if network is None:
        return None
    applied = bool(config.warm_network)
    share = network.known_personally_share
    multiplier = (1.0 - share) + share * config.warm_conversion_multiplier
    outreach = network.reachable_contacts * config.outreach_purchase_rate
    return WarmEffect(
        known_personally_share=share,
        reachable_contacts=network.reachable_contacts,
        conversion_multiplier=multiplier if applied else 1.0,
        outreach_expected_sales=outreach if applied else 0.0,
        applied=applied,
        source=network.source,
    )


def warm_conversion_factor(profile: Profile, config: ModelConfig = DEFAULT_CONFIG) -> float:
    """Conversion multiplier from the warm share of reach (1.0 without a warm network)."""
    effect = warm_effect(profile, config)
    return 1.0 if effect is None else effect.conversion_multiplier


def outreach_expected_sales(profile: Profile, config: ModelConfig = DEFAULT_CONFIG) -> float:
    """Flat expected sales from direct outreach in the launch window (0 without a warm network).

    This is the average in-budget product's figure; ``simulate.outreach_scales``
    scales it per product.
    """
    effect = warm_effect(profile, config)
    return 0.0 if effect is None else effect.outreach_expected_sales


def warm_reason(
    profile: Profile, config: ModelConfig = DEFAULT_CONFIG, outreach_scale: Optional[float] = None
) -> str:
    """One line for the drivers table, with sources and assumptions named.

    ``outreach_scale`` is the product's outreach scale; None describes the
    flat rate.
    """
    effect = warm_effect(profile, config)
    if effect is None:
        return "No warm network in the profile: no adjustment."
    head = "Warm network: x%.3f (%.0f%% know you personally, %d contacts)." % (
        effect.conversion_multiplier if effect.applied else 1.0,
        100 * effect.known_personally_share,
        effect.reachable_contacts,
    )
    if not effect.applied:
        return head + " Switched off."
    return (
        "%s Warm buyers are taken to convert at %gx cold ones: EXTRAPOLATED from Schmitt, Skiera and "
        "Van den Bulte 2011 (a bank) and Trusov, Bucklin and Pauwels 2009 (sourced range 1.2 to 1.3x). "
        "Separately, direct outreach adds about %.2f expected sales (%d contacts x %g%%, an ASSUMPTION%s); "
        "that channel is not part of this per-impression rate."
        % (
            head,
            config.warm_conversion_multiplier,
            effect.outreach_expected_sales * (1.0 if outreach_scale is None else outreach_scale),
            effect.reachable_contacts,
            100 * config.outreach_purchase_rate,
            ""
            if outreach_scale is None
            else ", x%.2f for this product's conversion against the average in-budget product" % outreach_scale,
        )
    )


def warm_summary(profile: Profile, config: ModelConfig = DEFAULT_CONFIG) -> Optional[Dict[str, Any]]:
    """The warm network block of the report, or None without one."""
    effect = warm_effect(profile, config)
    if effect is None:
        return None
    return {
        "known_personally_share": effect.known_personally_share,
        "reachable_contacts": effect.reachable_contacts,
        "source": effect.source,
        "applied": effect.applied,
        "conversion_multiplier": effect.conversion_multiplier,
        "warm_conversion_multiplier": config.warm_conversion_multiplier,
        "outreach_purchase_rate": config.outreach_purchase_rate,
        "outreach_expected_sales_per_product": effect.outreach_expected_sales,
        "note": "The 1.25x warm multiplier is extrapolated from a bank and a social network site; "
        "the 2% outreach rate is an assumption. Outreach sales per product are this average-product "
        "figure times the product's conversion multiplier over the in-budget average (see each "
        "ticket's outreach_scale). Hook for the future vouch/trust feature.",
    }
