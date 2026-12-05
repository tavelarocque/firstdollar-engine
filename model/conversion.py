"""Conversion prior and empirical Bayes shrinkage.

Conversion means purchases per unit of reach (per viewer of the promotion
posts). The prior mean comes from Stan's tier revenue figures, interpolated smoothly
in log10(followers) between tier midpoints; the creator's own past sales pull the estimate toward their own rate in proportion to how much
data they have.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Union

import numpy as np

from . import priors
from .priors import ModelConfig
from .profile import PastSales

ArrayLike = Union[float, np.ndarray]


def tier_for_followers(followers: float) -> str:
    """Return the Stan follower tier key for a follower count."""
    for key, _label, low, high in priors.TIERS:
        if followers >= low and (high is None or followers < high):
            return key
    return priors.TIERS[0][0]


def tier_label(tier: str) -> str:
    """Human-readable label for a tier key."""
    for key, label, _low, _high in priors.TIERS:
        if key == tier:
            return label
    return tier


def tier_base_conversion(tier: str, config: ModelConfig) -> float:
    """Conversion at a tier midpoint, at the $67 anchor price with neutral fit.

    Implied sales per month (tier revenue / 67) divided by the assumed typical
    monthly reach for the tier. ``base_conversion`` interpolates between these.
    """
    sales_per_month = config.tier_monthly_revenue[tier] / config.overall_avg_per_sale
    return sales_per_month / config.tier_typical_monthly_reach[tier]


def _by_followers(followers: ArrayLike, values: Dict[str, float], config: ModelConfig) -> ArrayLike:
    """A per-tier quantity as a smooth function of followers.

    Values are pinned at the tier midpoints and interpolated log-linearly in
    log10(followers); outside the first and last midpoints the end values are
    held flat. With ``interpolate_tiers`` off this is the plain step function.
    """
    followers = np.asarray(followers, dtype=float)
    keys = [tier[0] for tier in priors.TIERS]
    if not config.interpolate_tiers:
        edges = np.array([tier[2] for tier in priors.TIERS[1:]], dtype=float)
        index = np.searchsorted(edges, followers, side="right")
        return np.array([values[key] for key in keys])[index]
    x = np.log10(np.maximum(followers, 1.0))
    xp = [config.tier_log10_midpoints[key] for key in keys]
    fp = [np.log(values[key]) for key in keys]
    return np.exp(np.interp(x, xp, fp))


def revenue_anchor(followers: ArrayLike, config: ModelConfig) -> ArrayLike:
    """Stan's average monthly revenue, interpolated to this follower count."""
    return _by_followers(followers, config.tier_monthly_revenue, config)


def typical_reach(followers: ArrayLike, config: ModelConfig) -> ArrayLike:
    """Assumed typical 30-day reach, interpolated to this follower count."""
    return _by_followers(followers, config.tier_typical_monthly_reach, config)


def base_conversion(followers: ArrayLike, config: ModelConfig) -> ArrayLike:
    """Conversion prior at the $67 anchor with neutral fit, for a follower count.

    Implied sales per month (revenue anchor / 67) divided by typical reach.
    Smooth in followers: no jump when an account crosses a tier boundary.
    """
    sales_per_month = revenue_anchor(followers, config) / config.overall_avg_per_sale
    return sales_per_month / typical_reach(followers, config)


def price_factor(price: ArrayLike, config: ModelConfig) -> ArrayLike:
    """Conversion multiplier for a price relative to the $67 anchor."""
    return (np.asarray(price, dtype=float) / config.overall_avg_per_sale) ** (
        -config.price_elasticity
    )


def fit_factor(fit_score: ArrayLike, config: ModelConfig) -> ArrayLike:
    """Map a fit score in [0, 1] linearly onto the fit multiplier range."""
    low, high = config.fit_multiplier_range
    return low + (high - low) * np.clip(np.asarray(fit_score, dtype=float), 0.0, 1.0)


def format_factor(product_type: Optional[str], config: ModelConfig) -> float:
    """Relative demand multiplier for a product type (1.0 if unknown or not given)."""
    if product_type is None:
        return 1.0
    return float(config.format_conversion_multiplier.get(product_type, 1.0))


def prior_mean_conversion(
    tier_base: ArrayLike,
    price: ArrayLike,
    fit_score: ArrayLike,
    config: ModelConfig,
    format_multiplier: ArrayLike = 1.0,
) -> ArrayLike:
    """Prior mean conversion: base x price factor x fit factor x format factor, clipped."""
    low, high = config.conversion_bounds
    mean = (
        np.asarray(tier_base, dtype=float)
        * price_factor(price, config)
        * fit_factor(fit_score, config)
        * np.asarray(format_multiplier, dtype=float)
    )
    return np.clip(mean, low, high)


def shrinkage_weight(own_viewers: float, pseudo_viewers: float) -> float:
    """Weight on the creator's own data: n / (n + m)."""
    if own_viewers <= 0:
        return 0.0
    return float(own_viewers / (own_viewers + pseudo_viewers))


@dataclass(frozen=True)
class ConversionPosterior:
    """Beta posterior over conversion for one product, with its ingredients."""

    tier: str
    revenue_anchor: float
    typical_reach: float
    base_conversion: float
    price_factor: float
    fit_factor: float
    format_factor: float
    prior_mean: float
    pseudo_sales: float
    pseudo_viewers: float
    alpha: float
    beta: float
    own_viewers: float
    own_sales: float
    weight_on_own_data: float

    @property
    def mean(self) -> float:
        """Posterior mean conversion."""
        return self.alpha / (self.alpha + self.beta)


def conversion_posterior(
    followers: float,
    price: float,
    fit_score: float,
    past_sales: Optional[PastSales],
    config: ModelConfig,
    product_type: Optional[str] = None,
) -> ConversionPosterior:
    """Build the Beta posterior over conversion for one product.

    The prior is worth a fixed number of pseudo-sales k (default 5), which is
    m = k / p0 pseudo-viewers where p0 is the prior mean for this product:
    Beta(k, m - k). Own data adds ``sales`` successes out of ``viewers``
    trials, so the posterior mean is w x own rate + (1 - w) x p0 with
    w = n / (n + m).

    If past_sales carries an avg_price, the observed sales are first rescaled
    to this product's price with the same elasticity the prior uses, so cheap
    past sales do not overstate demand for an expensive product.
    """
    tier = tier_for_followers(followers)
    base = float(base_conversion(followers, config))
    p_factor = float(price_factor(price, config))
    f_factor = float(fit_factor(fit_score, config))
    fmt_factor = format_factor(product_type, config)
    p0 = float(prior_mean_conversion(base, price, fit_score, config, fmt_factor))
    pseudo_sales = float(config.prior_pseudo_sales)
    m = pseudo_sales / p0
    alpha = pseudo_sales
    beta = m - pseudo_sales

    own_viewers = 0.0
    own_sales = 0.0
    if past_sales is not None and past_sales.viewers > 0:
        own_viewers = float(past_sales.viewers)
        own_sales = float(past_sales.count)
        if past_sales.avg_price:
            own_sales *= (price / past_sales.avg_price) ** (-config.price_elasticity)
        own_sales = min(own_sales, own_viewers)
        alpha += own_sales
        beta += own_viewers - own_sales

    return ConversionPosterior(
        tier=tier,
        revenue_anchor=float(revenue_anchor(followers, config)),
        typical_reach=float(typical_reach(followers, config)),
        base_conversion=base,
        price_factor=p_factor,
        fit_factor=f_factor,
        format_factor=fmt_factor,
        prior_mean=p0,
        pseudo_sales=pseudo_sales,
        pseudo_viewers=m,
        alpha=alpha,
        beta=beta,
        own_viewers=own_viewers,
        own_sales=own_sales,
        weight_on_own_data=shrinkage_weight(own_viewers, m),
    )
