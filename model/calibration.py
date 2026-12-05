"""Calibration check against Stan's tier revenue figures.

Simulates a population of synthetic creators in each follower tier, runs the
same reach x conversion x price draw the product simulation uses, and compares
mean monthly revenue with Stan's published tier means.

What this proves: the wiring is consistent, and the ASSUMPTION defaults in
priors.py (typical reach per tier, product mix, elasticity, capacity) add up
to Stan's four numbers. What it does not prove: that the model predicts any
individual creator well. The typical-reach assumptions were tuned to make this
table match, so a match is expected, not evidence.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional

import numpy as np

from . import priors
from .conversion import (
    base_conversion,
    prior_mean_conversion,
    sample_fit,
    segment_multiplier,
    tier_label,
)
from .priors import DEFAULT_CONFIG, ModelConfig
from .simulate import lognormal_reach, stream


@dataclass(frozen=True)
class CalibrationRow:
    """Simulated versus published mean monthly revenue for one tier."""

    tier: str
    label: str
    target: float
    simulated: float
    ratio: float
    within_tolerance: bool
    mean_reach: float
    mean_sales: float
    avg_per_sale: float
    share_with_a_sale: float


def simulate_population(
    tier: str, n: int, config: ModelConfig, rng: np.random.Generator
) -> Dict[str, np.ndarray]:
    """Draw ``n`` synthetic creators in a tier and one 30-day outcome for each."""
    low, high = config.calibration_follower_range[tier]
    followers = np.exp(rng.uniform(np.log(low), np.log(high), size=n))
    view_rate = config.calibration_view_rate[tier] * np.exp(
        config.calibration_view_rate_sigma * rng.standard_normal(n)
    )
    avg_views = followers * view_rate
    share = rng.beta(*config.calibration_segment_share_beta, size=n)
    _used, share_multiplier = segment_multiplier(share, config)
    centre = avg_views * config.planned_promotions * config.overlap_discount
    reach = lognormal_reach(centre, config.reach_sigma_fallback, rng.standard_normal(n))

    types = list(config.calibration_product_mix.keys())
    weights = np.array([config.calibration_product_mix[t] for t in types], dtype=float)
    type_index = rng.choice(len(types), size=n, p=weights / weights.sum())
    price = np.array([config.avg_per_sale[t] for t in types])[type_index]
    fit_mean = rng.beta(*config.calibration_fit_beta, size=n)
    fit = sample_fit(fit_mean, config.fit_sd_default, config, rng, n)
    fmt = np.array([config.format_conversion_multiplier.get(t, 1.0) for t in types])[type_index]

    p0 = prior_mean_conversion(
        base_conversion(followers, config), price, fit, config, fmt, share_multiplier
    )
    pseudo_sales = config.prior_pseudo_sales
    conversion = rng.beta(pseudo_sales, pseudo_sales / p0 - pseudo_sales)
    sales = rng.poisson(reach * conversion).astype(float)

    hours = rng.uniform(*config.calibration_hours_range, size=n)
    capacity = np.floor(hours * config.weeks_per_month * config.calls_per_hour)
    is_meeting = np.array([t == "meeting" for t in types])[type_index]
    sales = np.where(is_meeting, np.minimum(sales, capacity), sales)

    return {
        "followers": followers,
        "reach": reach,
        "price": price,
        "sales": sales,
        "revenue": sales * price,
    }


def calibrate(
    config: ModelConfig = DEFAULT_CONFIG,
    n_per_tier: Optional[int] = None,
    seed: int = 0,
) -> List[CalibrationRow]:
    """Simulate every tier and compare mean monthly revenue with Stan's figure."""
    n = int(n_per_tier or config.calibration_creators_per_tier)
    rows: List[CalibrationRow] = []
    for tier, _label, _low, _high in priors.TIERS:
        population = simulate_population(tier, n, config, stream(seed, "calibration", tier))
        target = config.tier_monthly_revenue[tier]
        simulated = float(population["revenue"].mean())
        total_sales = float(population["sales"].sum())
        ratio = simulated / target
        rows.append(
            CalibrationRow(
                tier=tier,
                label=tier_label(tier),
                target=target,
                simulated=simulated,
                ratio=ratio,
                within_tolerance=abs(ratio - 1.0) <= config.calibration_tolerance,
                mean_reach=float(population["reach"].mean()),
                mean_sales=float(population["sales"].mean()),
                avg_per_sale=float(population["revenue"].sum() / total_sales) if total_sales else 0.0,
                share_with_a_sale=float(np.mean(population["sales"] >= 1)),
            )
        )
    return rows


def calibration_summary(
    config: ModelConfig = DEFAULT_CONFIG,
    n_per_tier: Optional[int] = None,
    seed: int = 0,
) -> Dict[str, Any]:
    """The calibration check as a JSON-ready dict, for the report and the platform."""
    rows = calibrate(config, n_per_tier=n_per_tier, seed=seed)
    return {
        "tolerance": config.calibration_tolerance,
        "all_within_tolerance": all(row.within_tolerance for row in rows),
        "creators_per_tier": int(n_per_tier or config.calibration_creators_per_tier),
        "seed": seed,
        "source": priors.STAN_SOURCE_URL,
        "note": "Synthetic creators per follower tier compared with Stan's tier means. "
        "The reach assumptions were tuned to this table, so it checks the wiring only.",
        "tiers": [
            {
                "tier": row.tier,
                "label": row.label,
                "stan_mean_monthly_revenue": row.target,
                "simulated_mean_monthly_revenue": round(row.simulated, 2),
                "ratio": round(row.ratio, 4),
                "within_tolerance": row.within_tolerance,
                "share_with_a_sale": round(row.share_with_a_sale, 4),
                "avg_per_sale": round(row.avg_per_sale, 2),
            }
            for row in rows
        ],
    }


def suggest_typical_reach(
    config: ModelConfig = DEFAULT_CONFIG,
    n_per_tier: int = 400_000,
    seed: int = 0,
    iterations: int = 12,
) -> Dict[str, float]:
    """Tune TIER_TYPICAL_MONTHLY_REACH so each tier reproduces Stan's figure.

    Simulated revenue in a tier is close to inversely proportional to that
    tier's typical reach. Because of the interpolation a tier also leans a
    little on its neighbours' values, so the rescaling by simulated / target is
    repeated until it settles. Paste the result into priors.py.
    """
    reach = dict(config.tier_typical_monthly_reach)
    for _ in range(iterations):
        rows = calibrate(replace(config, tier_typical_monthly_reach=dict(reach)), n_per_tier, seed)
        for row in rows:
            reach[row.tier] *= row.ratio
    return reach


def format_calibration_table(
    rows: List[CalibrationRow], config: ModelConfig = DEFAULT_CONFIG
) -> str:
    """Plain-text comparison table."""
    header = "%-12s %12s %12s %8s %7s %12s %10s %10s" % (
        "Tier",
        "Stan mean",
        "Simulated",
        "Ratio",
        "OK?",
        "Mean reach",
        "$ per sale",
        "Any sale",
    )
    lines = [
        "Calibration: mean monthly revenue per synthetic creator vs Stan tier means",
        "Tolerance: within %.0f%% of the Stan figure" % (100 * config.calibration_tolerance),
        "",
        header,
        "-" * len(header),
    ]
    for row in rows:
        lines.append(
            "%-12s %12s %12s %8.3f %7s %12s %10s %9.0f%%"
            % (
                row.label,
                "$%.0f" % row.target,
                "$%.0f" % row.simulated,
                row.ratio,
                "yes" if row.within_tolerance else "NO",
                "{:,.0f}".format(row.mean_reach),
                "$%.0f" % row.avg_per_sale,
                100 * row.share_with_a_sale,
            )
        )
    lines.append("")
    lines.append(
        "Stan overall average per sale is $%.0f. Reach assumptions were tuned to this "
        "table, so a match checks the wiring only." % config.overall_avg_per_sale
    )
    return "\n".join(lines)
