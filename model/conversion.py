"""Conversion prior and empirical Bayes shrinkage.

Conversion means purchases per unit of reach (per viewer of the promotion
posts). The prior comes from Stan's tier revenue figures; the creator's own
past sales pull the estimate toward their own rate in proportion to how much
data they have.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Union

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
    """Tier conversion at the $67 anchor price with neutral fit.

    Implied sales per month (tier revenue / 67) divided by the assumed typical
    monthly reach for the tier.
    """
    sales_per_month = config.tier_monthly_revenue[tier] / config.overall_avg_per_sale
    return sales_per_month / config.tier_typical_monthly_reach[tier]


def price_factor(price: ArrayLike, config: ModelConfig) -> ArrayLike:
    """Conversion multiplier for a price relative to the $67 anchor."""
    return (np.asarray(price, dtype=float) / config.overall_avg_per_sale) ** (
        -config.price_elasticity
    )


def fit_factor(fit_score: ArrayLike, config: ModelConfig) -> ArrayLike:
    """Map a fit score in [0, 1] linearly onto the fit multiplier range."""
    low, high = config.fit_multiplier_range
    return low + (high - low) * np.clip(np.asarray(fit_score, dtype=float), 0.0, 1.0)


def prior_mean_conversion(
    tier_base: ArrayLike, price: ArrayLike, fit_score: ArrayLike, config: ModelConfig
) -> ArrayLike:
    """Prior mean conversion: tier base x price factor x fit factor, clipped."""
    low, high = config.conversion_bounds
    mean = np.asarray(tier_base, dtype=float) * price_factor(price, config) * fit_factor(
        fit_score, config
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
    tier_base: float
    price_factor: float
    fit_factor: float
    prior_mean: float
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
) -> ConversionPosterior:
    """Build the Beta posterior over conversion for one product.

    Prior: Beta(p0 x m, (1 - p0) x m) where p0 is the prior mean and m the
    pseudo-viewer count. Own data adds ``sales`` successes out of ``viewers``
    trials, so the posterior mean is w x own rate + (1 - w) x p0 with
    w = n / (n + m).

    If past_sales carries an avg_price, the observed sales are first rescaled
    to this product's price with the same elasticity the prior uses, so cheap
    past sales do not overstate demand for an expensive product.
    """
    tier = tier_for_followers(followers)
    base = tier_base_conversion(tier, config)
    p_factor = float(price_factor(price, config))
    f_factor = float(fit_factor(fit_score, config))
    p0 = float(prior_mean_conversion(base, price, fit_score, config))
    m = config.shrinkage_pseudo_viewers
    alpha = p0 * m
    beta = (1.0 - p0) * m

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
        tier_base=base,
        price_factor=p_factor,
        fit_factor=f_factor,
        prior_mean=p0,
        alpha=alpha,
        beta=beta,
        own_viewers=own_viewers,
        own_sales=own_sales,
        weight_on_own_data=shrinkage_weight(own_viewers, m),
    )
