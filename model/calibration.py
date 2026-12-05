"""Calibration check against Stan's tier revenue figures.

Simulates a population of synthetic creators in each follower tier, runs the
same reach x conversion x price draw the product simulation uses, and compares
mean monthly revenue with Stan's published tier means.

Each creator's sales are taken in expectation over the launch noise (Poisson)
and the creator multiplier H (Gauss-Hermite quadrature), not sampled: with H
at sigma 1.6 a sampled mean wanders by 10% or more between seeds, which would
swamp the check. Calls are capped at the creator's capacity, so for them the
expectation is E[min(N, capacity)].

What this proves: the wiring is consistent, and the ASSUMPTION defaults in
priors.py (the reach curve, product mix, elasticity, capacity) add up
to Stan's four numbers. What it does not prove: that the model predicts any
individual creator well. The conversion adjustment per tier was tuned to make
this table match, so a match is expected, not evidence.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional

import numpy as np

from . import priors
from .conversion import (
    base_conversion,
    capped_poisson_mean,
    creator_quadrature,
    prior_mean_conversion,
    sample_fit,
    segment_multiplier,
    tier_label,
    typical_views_per_post,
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
    # Median views per post follow the typical-views curve; creators spread
    # around it lognormally.
    avg_views = typical_views_per_post(followers, config) * np.exp(
        config.calibration_view_rate_sigma * rng.standard_normal(n)
    )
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
    rate = reach * conversion

    # Creator heterogeneity: a mean-one multiplier H per synthetic creator
    # (none has a sales history, so the full sigma_H applies), averaged out
    # by quadrature together with the Poisson launch noise.
    sigma_h = float(config.creator_sigma_h) if config.creator_heterogeneity else 0.0
    h, w = creator_quadrature(sigma_h)
    mu = rate[:, None] * h[None, :]
    p_sale = ((1.0 - np.exp(-mu)) * w).sum(axis=1)

    hours = rng.uniform(*config.calibration_hours_range, size=n)
    capacity = np.floor(hours * config.weeks_per_month / (1.0 / config.calls_per_hour + config.meeting_prep_hours) + 1e-9)
    is_meeting = np.array([t == "meeting" for t in types])[type_index]
    sales = rate.copy()
    if is_meeting.any():
        sales[is_meeting] = (capped_poisson_mean(mu[is_meeting], capacity[is_meeting][:, None]) * w).sum(axis=1)

    return {
        "followers": followers,
        "reach": reach,
        "price": price,
        "sales": sales,
        "p_sale": p_sale,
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
                share_with_a_sale=float(np.mean(population["p_sale"])),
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
        "The conversion adjustment was tuned to this table, so it checks the wiring only.",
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


def suggest_conversion_adjustment(
    config: ModelConfig = DEFAULT_CONFIG,
    n_per_tier: int = 400_000,
    seed: int = 0,
    iterations: int = 12,
) -> Dict[str, float]:
    """Tune TIER_CONVERSION_ADJUSTMENT so each tier reproduces Stan's figure.

    Conversion per viewer is backed out: simulated revenue in a tier is close
    to proportional to that tier's adjustment, so each adjustment is divided
    by simulated / target. Because of the interpolation a tier also leans a
    little on its neighbours' values, so this is repeated until it settles.
    Paste the result into priors.py.
    """
    adjustment = dict(config.tier_conversion_adjustment)
    for _ in range(iterations):
        rows = calibrate(replace(config, tier_conversion_adjustment=dict(adjustment)), n_per_tier, seed)
        for row in rows:
            adjustment[row.tier] /= row.ratio
    return adjustment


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
        "Mean impr.",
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
        "Stan overall average per sale is $%.0f. The conversion adjustment was tuned to "
        "this table, so a match checks the wiring only." % config.overall_avg_per_sale
    )
    return "\n".join(lines)
