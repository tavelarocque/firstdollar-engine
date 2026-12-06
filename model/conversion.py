"""Conversion prior and empirical Bayes shrinkage.

Conversion means purchases per viewer of the promotion posts. The prior mean
comes from Stan's tier revenue figures, interpolated smoothly in
log10(followers) between tier midpoints, then adjusted by a small set of
multipliers (price, fit, format, segment) whose stack is clipped. The creator's
own past sales pull the estimate toward their own rate in proportion to how
much data they have.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple, Union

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
    """Conversion at a tier midpoint, at the $67 anchor price with neutral fit."""
    return float(base_conversion(10 ** config.tier_log10_midpoints[tier], config))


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


def typical_views_per_post(followers: ArrayLike, config: ModelConfig) -> ArrayLike:
    """Typical views per post: V_ref x (followers / F_ref) ^ b, with no cap.

    V_ref = F_ref x the views per follower at F_ref. The slope b is from
    YouNiverse (see priors.py). Views per follower fall smoothly as
    followers ^ (b - 1) at every size.
    """
    followers = np.maximum(np.asarray(followers, dtype=float), 0.0)
    ref = config.reach_ref_followers
    # 0 followers gives 0 views (0 ** b = 0 for b > 0): no log is taken.
    return ref * config.reach_ref_views_per_follower * (followers / ref) ** config.reach_follower_elasticity


def typical_reach(followers: ArrayLike, config: ModelConfig) -> ArrayLike:
    """Typical 30-day reach: typical views per post x the default promotions and overlap.

    The defaults, not the run's settings: a run that plans more promotions
    gets more reach than the typical creator the conversion is calibrated on.
    """
    return typical_views_per_post(followers, config) * priors.PLANNED_PROMOTIONS * priors.OVERLAP_DISCOUNT


def conversion_adjustment(followers: ArrayLike, config: ModelConfig) -> ArrayLike:
    """The tuned calibration adjustment, interpolated to this follower count."""
    return _by_followers(followers, config.tier_conversion_adjustment, config)


def conversion_followers(followers: ArrayLike, config: ModelConfig) -> ArrayLike:
    """The follower count the base conversion rate is read at.

    Below ``conversion_min_followers`` (the first tier midpoint) the rate per
    impression is held at its value there (see priors.CONVERSION_MIN_FOLLOWERS).
    """
    return np.maximum(np.asarray(followers, dtype=float), float(config.conversion_min_followers))


def base_conversion(followers: ArrayLike, config: ModelConfig) -> ArrayLike:
    """Conversion prior at the $67 anchor with neutral fit, for a follower count.

    Implied sales per month (revenue anchor / 67) divided by typical reach,
    times the calibration adjustment. Smooth in followers: no jump when an
    account crosses a tier boundary. Held flat below the first tier midpoint
    (``conversion_followers``), so it is defined at 0 followers.
    """
    at = conversion_followers(followers, config)
    sales_per_month = revenue_anchor(at, config) / config.overall_avg_per_sale
    return sales_per_month / typical_reach(at, config) * conversion_adjustment(at, config)


def raw_price_factor(price: ArrayLike, config: ModelConfig) -> ArrayLike:
    """Unclipped price multiplier: (price / anchor) ** (-elasticity)."""
    return (np.asarray(price, dtype=float) / config.overall_avg_per_sale) ** (
        -config.price_elasticity
    )


def price_factor(price: ArrayLike, config: ModelConfig) -> ArrayLike:
    """Conversion multiplier for a price relative to the $67 anchor.

    Clipped to ``price_multiplier_clip``: outside the price range Stan's data
    covers, a cheaper price is not assumed to convert better (and a dearer one
    not worse), so underpricing cannot buy conversion without limit.
    """
    low, high = config.price_multiplier_clip
    return np.clip(raw_price_factor(price, config), low, high)


@dataclass(frozen=True)
class FitShrinkage:
    """How one fit score was shrunk toward its group mean."""

    raw: float
    sd: float
    target: float
    target_source: str
    group_size: int
    tau: float
    tau_floored: bool
    k: float
    shrunk: float
    sd_after: float


def shrink_fits(candidates: Sequence[Any], config: ModelConfig) -> Dict[str, FitShrinkage]:
    """Shrink every candidate's fit score toward its group mean.

    Smith and Winkler (2006): fit_shrunk = m + k x (fit - m) with
    k = tau^2 / (tau^2 + sd^2).

    m is the mean fit of the candidates of the same product type when there
    are at least ``fit_shrink_min_group`` of them; otherwise the fallback
    (the mean of all candidates, or 0.5, per ``fit_shrink_fallback``). A lone
    candidate always shrinks toward 0.5.

    tau^2 is the sample variance of the fit scores across all candidates minus
    their average noise variance, floored at ``fit_shrink_tau_floor`` squared.

    Each candidate needs ``name``, ``type``, ``fit_score`` and ``fit_sd``
    (None means the default sd). Returns a dict keyed by candidate name.
    """
    fits = np.array([c.fit_score for c in candidates], dtype=float)
    sds = np.array(
        [config.fit_sd_default if c.fit_sd is None else c.fit_sd for c in candidates], dtype=float
    )
    floor = config.fit_shrink_tau_floor**2
    estimate = float(np.var(fits, ddof=1) - np.mean(sds**2)) if len(fits) >= 2 else -np.inf
    tau2 = max(estimate, floor)
    tau_floored = estimate <= floor

    result: Dict[str, FitShrinkage] = {}
    for candidate, fit, sd in zip(candidates, fits, sds):
        group = [c.fit_score for c in candidates if c.type == candidate.type]
        if len(group) >= config.fit_shrink_min_group:
            target, source = float(np.mean(group)), "the mean of the %d %s candidates" % (len(group), candidate.type)
        elif config.fit_shrink_fallback == "all" and len(fits) >= 2:
            target, source = float(fits.mean()), "the mean of all %d candidates" % len(fits)
        else:
            target, source = float(config.fit_neutral), "the neutral fit"
        if not config.fit_shrinkage or sd <= 0:
            k = 1.0
        else:
            k = tau2 / (tau2 + sd**2)
        result[candidate.name] = FitShrinkage(
            raw=float(fit),
            sd=float(sd),
            target=target,
            target_source=source,
            group_size=len(group),
            tau=float(np.sqrt(tau2)),
            tau_floored=bool(tau_floored),
            k=float(k),
            shrunk=float(target + k * (fit - target)),
            sd_after=float(sd * np.sqrt(k)),
        )
    return result


def fit_factor(fit_score: ArrayLike, config: ModelConfig) -> ArrayLike:
    """Map a fit score in [0, 1] linearly onto the fit multiplier range."""
    low, high = config.fit_multiplier_range
    return low + (high - low) * np.clip(np.asarray(fit_score, dtype=float), 0.0, 1.0)


def sample_fit(
    mean: ArrayLike, sd: float, config: ModelConfig, rng: np.random.Generator, size: int
) -> ArrayLike:
    """Draw fit scores from a beta distribution with the given mean and sd.

    Beta(mean x nu, (1 - mean) x nu) with nu = mean x (1 - mean) / sd^2 - 1.
    The sd is capped at ``fit_sd_max_share`` of its largest possible value so
    the distribution stays single-peaked. With sd = 0, or a mean of exactly 0
    or 1, there is nothing to sample and the mean is returned as is. ``mean``
    may be an array of length ``size`` (one creator per element).
    """
    mean_array = np.asarray(mean, dtype=float)
    spread_limit = np.sqrt(mean_array * (1.0 - mean_array))
    if sd <= 0 or np.all(spread_limit <= 0):
        return mean
    safe_limit = np.where(spread_limit > 0, spread_limit, 1.0)
    used_sd = np.minimum(sd, config.fit_sd_max_share * safe_limit)
    nu = safe_limit**2 / used_sd**2 - 1.0
    inside = np.clip(mean_array, 1e-9, 1.0 - 1e-9)
    draws = rng.beta(inside * nu, (1.0 - inside) * nu, size=size)
    return np.where(spread_limit > 0, draws, mean_array)


def format_factor(product_type: Optional[str], config: ModelConfig) -> float:
    """Relative demand multiplier for a product type (1.0 if unknown or not given)."""
    if product_type is None:
        return 1.0
    return float(config.format_conversion_multiplier.get(product_type, 1.0))


def segment_multiplier(share, config: ModelConfig):
    """Conversion multiplier for a target segment: floored share x relevance.

    A product is shown to the whole audience but only its target segment is in
    the market for it, so sales per viewer scale with the segment's share. The
    relevance factor says how much likelier a viewer inside the segment is to
    buy than the average viewer. ``share`` may be None (unknown segment), in
    which case the neutral share 1 / relevance is used and the multiplier is
    1.0. Works on arrays too. Returns (share used, multiplier).
    """
    if share is None:
        used = 1.0 / config.segment_relevance_factor
    else:
        used = np.clip(np.asarray(share, dtype=float), config.segment_share_floor, 1.0)
        if used.ndim == 0:
            used = float(used)
    return used, used * config.segment_relevance_factor


def clip_adjustment(factors: Dict[str, ArrayLike], config: ModelConfig) -> ArrayLike:
    """Factor that pulls the stacked multipliers back inside the allowed band.

    The product of the multipliers named in ``config.clipped_multipliers`` is
    clipped to ``config.multiplier_clip``. Returns clipped / raw: 1.0 when the
    stack is inside the band, below 1 when it was too high, above 1 when it
    was too low.
    """
    group = np.asarray(1.0)
    for name in config.clipped_multipliers:
        group = group * np.asarray(factors.get(name, 1.0), dtype=float)
    low, high = config.multiplier_clip
    return np.clip(group, low, high) / group


def prior_mean_conversion(
    tier_base: ArrayLike,
    price: ArrayLike,
    fit_score: ArrayLike,
    config: ModelConfig,
    format_multiplier: ArrayLike = 1.0,
    segment_factor: ArrayLike = 1.0,
    purchasing_power_factor: ArrayLike = 1.0,
    warm_network_factor: ArrayLike = 1.0,
) -> ArrayLike:
    """Prior mean conversion per viewer of the promotion posts.

    base x price factor x fit factor x format factor x segment factor x
    purchasing power factor, with the stacked multipliers clipped (see
    ``clip_adjustment``) and the result kept inside the numerical conversion
    bounds.
    """
    factors = {
        "price": price_factor(price, config),
        "fit": fit_factor(fit_score, config),
        "format": np.asarray(format_multiplier, dtype=float),
        "segment": np.asarray(segment_factor, dtype=float),
        "purchasing_power": np.asarray(purchasing_power_factor, dtype=float),
        "warm_network": np.asarray(warm_network_factor, dtype=float),
    }
    mean = np.asarray(tier_base, dtype=float) * clip_adjustment(factors, config)
    for value in factors.values():
        mean = mean * value
    low, high = config.conversion_bounds
    return np.clip(mean, low, high)


def own_sales_at_price(
    past_sales: Optional[PastSales], price: float, config: ModelConfig
) -> Tuple[float, float]:
    """The creator's own evidence as (viewers, sales), rescaled to this price.

    If past_sales carries an avg_price, the observed sales are rescaled with
    the same (clipped) price multiplier the prior uses, so cheap past sales do
    not overstate demand for an expensive product. Returns (0, 0) when there
    is no history.
    """
    if past_sales is None or past_sales.viewers <= 0:
        return 0.0, 0.0
    viewers = float(past_sales.viewers)
    # Sales from contacts asked directly update the outreach rate instead (warm.py).
    sales = past_sales.view_count
    if past_sales.avg_price:
        sales *= float(price_factor(price, config) / price_factor(past_sales.avg_price, config))
    return viewers, min(sales, viewers)


def beta_parameters(
    prior_mean: ArrayLike, own_viewers: float, own_sales: float, config: ModelConfig
) -> Tuple[ArrayLike, ArrayLike]:
    """Beta posterior parameters (alpha, beta) for a prior mean and own data.

    The prior holds k pseudo-sales, which is m = k / prior mean pseudo-viewers:
    Beta(k, m - k). Own data adds its sales and its non-buying viewers.
    ``prior_mean`` may be an array (one value per Monte Carlo draw).
    """
    pseudo_sales = float(config.prior_pseudo_sales)
    pseudo_viewers = pseudo_sales / np.asarray(prior_mean, dtype=float)
    alpha = pseudo_sales + own_sales
    beta = pseudo_viewers - pseudo_sales + (own_viewers - own_sales)
    return alpha, beta


def creator_sigma(followers: float, past_sales: Optional[PastSales], config: ModelConfig) -> Tuple[float, float]:
    """(sigma, w): the creator-level spread sigma_H x (1 - w) and the own-data weight w.

    w = n / (n + k / p_base), with n the viewers in the creator's past sales,
    k the prior's pseudo-sales and p_base the base conversion rate for the
    follower count. One w per creator, so the multiplier H stays common to all
    products. 0 spread when heterogeneity is switched off.
    """
    if not config.creator_heterogeneity:
        return 0.0, 0.0
    viewers = 0.0 if past_sales is None else max(float(past_sales.viewers), 0.0)
    pseudo_viewers = float(config.prior_pseudo_sales) / float(base_conversion(followers, config))
    w = shrinkage_weight(viewers, pseudo_viewers)
    return float(config.creator_sigma_h) * (1.0 - w), w


def creator_sigma_warm(followers: float, past_sales: Optional[PastSales], config: ModelConfig) -> float:
    """The warm channel's creator-level spread: sigma_warm x (1 - w), with the same w as ``creator_sigma``."""
    if not config.creator_heterogeneity:
        return 0.0
    _, w = creator_sigma(followers, past_sales, config)
    return float(config.creator_sigma_warm) * (1.0 - w)


def creator_multiplier(z: ArrayLike, sigma: float) -> np.ndarray:
    """H = exp(-sigma^2 / 2 + sigma z) for standard normal draws z, so E[H] = 1.

    The draws are then divided by their own sample mean, so the mean is
    exactly 1 in every run. At sigma 1.6 the sample mean of even 10,000
    lognormal draws wanders by a few percent (the right tail is heavy); H is
    there to spread outcomes, not to move the mean.
    """
    h = np.exp(-0.5 * sigma * sigma + sigma * np.asarray(z, dtype=float))
    mean = float(np.mean(h)) if h.size else 1.0
    return h / mean if mean > 0 else h


def creator_quadrature(sigma: float, nodes: int = 40) -> Tuple[np.ndarray, np.ndarray]:
    """Gauss-Hermite points (h_k, w_k) for averaging over the creator multiplier H.

    E[f(H)] = sum_k w_k f(h_k). The weights sum to 1 and the points are
    rescaled so sum_k w_k h_k = 1 exactly.
    """
    z, w = np.polynomial.hermite_e.hermegauss(int(nodes))
    w = w / w.sum()
    h = np.exp(-0.5 * sigma * sigma + sigma * z)
    return h / float(np.dot(w, h)), w


def capped_poisson_mean(rate: ArrayLike, capacity: ArrayLike) -> np.ndarray:
    """E[min(N, capacity)] for N ~ Poisson(rate), elementwise.

    Sums P(N > k) for k below the capacity. Where exp(-rate) underflows the
    rate is far above any capacity in use and the answer is min(rate, capacity).
    """
    rate = np.asarray(rate, dtype=float)
    uniform = np.ndim(capacity) == 0
    capacity = np.broadcast_to(np.asarray(capacity, dtype=float), rate.shape)
    top = int(np.max(capacity)) if capacity.size else 0
    pmf = np.exp(-rate)
    cdf = pmf.copy()
    total = np.zeros_like(rate)
    term = np.empty_like(rate)
    for k in range(top):
        # One capacity for every draw: k < capacity holds throughout, so no mask (same arithmetic, in place).
        if uniform:
            np.subtract(1.0, cdf, out=term)
            total += term
        else:
            total += np.where(k < capacity, 1.0 - cdf, 0.0)
        pmf *= rate
        pmf /= k + 1
        cdf += pmf
    return np.where(rate > 700.0, np.minimum(rate, capacity), total)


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
    conversion_adjustment: float
    price_factor: float
    price_factor_unclipped: float
    fit_factor: float
    format_factor: float
    segment_factor: float
    stacked_multiplier: float
    clip_factor: float
    prior_mean: float
    pseudo_sales: float
    pseudo_viewers: float
    alpha: float
    beta: float
    own_viewers: float
    own_sales: float
    weight_on_own_data: float
    purchasing_power_factor: float = 1.0
    warm_network_factor: float = 1.0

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
    segment_factor: float = 1.0,
    purchasing_power_factor: float = 1.0,
    warm_network_factor: float = 1.0,
) -> ConversionPosterior:
    """Build the Beta posterior over conversion for one product.

    Conversion is per viewer of the promotion posts. The prior mean p0 is the
    base rate for the follower count times the price, fit, format, segment and
    purchasing power multipliers, with the stack of fit x format x segment x
    purchasing power clipped to the configured band.

    The prior is worth a fixed number of pseudo-sales k (default 5), which is
    m = k / p0 pseudo-viewers: Beta(k, m - k). Own data adds ``sales``
    successes out of ``viewers`` trials, so the posterior mean is
    w x own rate + (1 - w) x p0 with w = n / (n + m).
    """
    tier = tier_for_followers(followers)
    base = float(base_conversion(followers, config))
    factors = {
        "price": float(price_factor(price, config)),
        "fit": float(fit_factor(fit_score, config)),
        "format": format_factor(product_type, config),
        "segment": float(segment_factor),
        "purchasing_power": float(purchasing_power_factor),
        "warm_network": float(warm_network_factor),
    }
    stacked = 1.0
    for name in config.clipped_multipliers:
        stacked *= factors.get(name, 1.0)
    clip = float(clip_adjustment(factors, config))
    p0 = float(
        prior_mean_conversion(
            base,
            price,
            fit_score,
            config,
            factors["format"],
            segment_factor,
            purchasing_power_factor,
            warm_network_factor,
        )
    )
    pseudo_sales = float(config.prior_pseudo_sales)
    m = pseudo_sales / p0
    own_viewers, own_sales = own_sales_at_price(past_sales, price, config)
    alpha, beta = beta_parameters(p0, own_viewers, own_sales, config)
    alpha, beta = float(alpha), float(beta)
    p_factor, f_factor, fmt_factor = factors["price"], factors["fit"], factors["format"]

    return ConversionPosterior(
        tier=tier,
        revenue_anchor=float(revenue_anchor(conversion_followers(followers, config), config)),
        typical_reach=float(typical_reach(conversion_followers(followers, config), config)),
        conversion_adjustment=float(conversion_adjustment(conversion_followers(followers, config), config)),
        base_conversion=base,
        price_factor=p_factor,
        price_factor_unclipped=float(raw_price_factor(price, config)),
        fit_factor=f_factor,
        format_factor=fmt_factor,
        segment_factor=float(segment_factor),
        stacked_multiplier=stacked,
        clip_factor=clip,
        prior_mean=p0,
        pseudo_sales=pseudo_sales,
        pseudo_viewers=m,
        alpha=alpha,
        beta=beta,
        own_viewers=own_viewers,
        own_sales=own_sales,
        weight_on_own_data=shrinkage_weight(own_viewers, m),
        purchasing_power_factor=float(purchasing_power_factor),
        warm_network_factor=float(warm_network_factor),
    )
