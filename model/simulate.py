"""Monte Carlo simulation of first-30-day revenue for each candidate product.

Effective reach for a product = audience reach x target segment share (floored)
x relevance factor. Per draw: effective reach ~ lognormal, conversion ~ Beta posterior, daily sales ~
Poisson(reach x conversion x day weight). The daily Poissons sum to
Poisson(reach x conversion), so the 30-day totals and the fan chart come from
the same draws and always agree.

Random streams are keyed by (seed, run, purpose, name). The "selection" run
ranks the products; the "confirmation" run re-simulates the winners on
independent draws (winner's curse correction). Reach draws are keyed by the
target segment, so two products aimed at the same segment share the same reach
draws and their revenues are correlated. A product's draws do not change when
other products are added to or removed from the profile.
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .conversion import ConversionPosterior, conversion_posterior
from .priors import DEFAULT_CONFIG, RANKING_METRICS, ModelConfig
from .profile import Audience, CandidateProduct, Constraints, Profile, normalise_segment

PERCENTILES = (10.0, 50.0, 90.0)

SELECTION_RUN = "selection"
CONFIRMATION_RUN = "confirmation"


def resolve_seed(seed: Optional[int]) -> int:
    """Return the seed to use: the given one, or a fresh random one."""
    if seed is not None:
        return int(seed)
    return int(np.random.SeedSequence().generate_state(1)[0])


def stream(seed: int, *labels: str) -> np.random.Generator:
    """Independent random generator for (seed, labels). Same inputs, same stream."""
    keys = [int(seed) & 0xFFFFFFFF] + [zlib.crc32(label.encode("utf-8")) for label in labels]
    return np.random.default_rng(np.random.SeedSequence(keys))


def reach_sigma(audience: Audience, config: ModelConfig) -> float:
    """Lognormal sigma of 30-day reach from the creator's post-to-post variability.

    Per-post coefficient of variation cv = std / mean. The campaign total over
    k promotion posts with pairwise correlation rho has
    cv_total^2 = cv^2 x (1 + (k - 1) x rho) / k, and a lognormal with that cv
    has sigma = sqrt(ln(1 + cv_total^2)). Falls back to the config default when
    the profile has no variability data.
    """
    low, high = config.reach_sigma_bounds
    std = audience.std_views_per_post
    if std is None or std <= 0 or audience.avg_views_per_post <= 0:
        return float(min(max(config.reach_sigma_fallback, low), high))
    cv2 = (std / audience.avg_views_per_post) ** 2
    k = max(float(config.planned_promotions), 1.0)
    rho = min(max(config.promo_view_correlation, 0.0), 1.0)
    cv2_total = cv2 * (1.0 + (k - 1.0) * rho) / k
    sigma = math.sqrt(math.log1p(cv2_total))
    return float(min(max(sigma, low), high))


def reach_centre(audience: Audience, config: ModelConfig) -> float:
    """Expected 30-day audience reach: avg views per post x promotions x overlap discount."""
    return audience.avg_views_per_post * config.planned_promotions * config.overlap_discount


def segment_multiplier(share, config: ModelConfig):
    """Effective-reach multiplier for a target segment: floored share x relevance.

    ``share`` may be None (unknown segment), in which case the neutral share
    1 / relevance is used and the multiplier is 1.0. Works on arrays too.
    Returns (share used, multiplier).
    """
    if share is None:
        used = 1.0 / config.segment_relevance_factor
    else:
        used = np.clip(np.asarray(share, dtype=float), config.segment_share_floor, 1.0)
        if used.ndim == 0:
            used = float(used)
    return used, used * config.segment_relevance_factor


def lognormal_reach(centre, sigma, z: np.ndarray) -> np.ndarray:
    """Reach draws with mean ``centre`` from standard normal draws ``z``."""
    centre = np.asarray(centre, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    return np.exp(np.log(centre) - 0.5 * sigma**2 + sigma * z)


def meeting_capacity(constraints: Constraints, config: ModelConfig) -> int:
    """Maximum calls in 30 days: hours per week x weeks x calls per hour.

    Zero if the creator said no to calls.
    """
    if not constraints.calls:
        return 0
    return int(math.floor(constraints.hours_per_week * config.weeks_per_month * config.calls_per_hour))


def resolve_price(product: CandidateProduct, config: ModelConfig) -> Tuple[float, str]:
    """Price for a product: its own price if set, else the Stan type average."""
    if product.price is not None:
        return float(product.price), "profile"
    return float(config.avg_per_sale[product.type]), "stan_type_average"


def day_weights(config: ModelConfig) -> np.ndarray:
    """Share of 30-day sales landing on each day 1..N (front-loaded decay)."""
    days = np.arange(config.fan_days, dtype=float)
    weights = np.exp(-days / config.fan_decay_tau_days)
    return weights / weights.sum()


@dataclass
class ProductSimulation:
    """All draws and inputs for one simulated product."""

    product: CandidateProduct
    price: float
    price_source: str
    posterior: ConversionPosterior
    audience_reach_centre: float
    segment_share_used: float
    segment_multiplier: float
    reach_centre: float
    reach_sigma: float
    capacity: Optional[int]
    feasible: bool
    reach: np.ndarray
    sales: np.ndarray
    revenue: np.ndarray
    hours: np.ndarray
    uncapped_sales: np.ndarray
    p_sale: float = 0.0
    fan_chart: Dict[str, List[float]] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    @property
    def revenue_per_hour_draws(self) -> np.ndarray:
        """Revenue per creator-hour, per draw."""
        return self.revenue / np.maximum(self.hours, 1e-9)

    @property
    def expected_revenue(self) -> float:
        """Mean 30-day revenue across draws."""
        return float(self.revenue.mean())

    @property
    def revenue_per_hour(self) -> float:
        """Expected revenue divided by expected creator-hours."""
        return float(self.revenue.mean() / max(float(self.hours.mean()), 1e-9))

    @property
    def sharpe_like(self) -> float:
        """Mean over standard deviation of revenue per creator-hour (heuristic)."""
        per_hour = self.revenue_per_hour_draws
        spread = float(per_hour.std())
        return float(per_hour.mean() / spread) if spread > 0 else 0.0


def _fan_chart(cumulative_revenue: np.ndarray) -> Dict[str, List[float]]:
    """Percentiles of cumulative revenue by day, with day 0 pinned at zero."""
    bands = np.percentile(cumulative_revenue, PERCENTILES, axis=0)
    zero = np.zeros((len(PERCENTILES), 1))
    bands = np.concatenate([zero, bands], axis=1)
    return {
        "day": list(range(bands.shape[1])),
        "p10": [float(v) for v in bands[0]],
        "p50": [float(v) for v in bands[1]],
        "p90": [float(v) for v in bands[2]],
    }


def simulate_product(
    profile: Profile,
    product: CandidateProduct,
    config: ModelConfig = DEFAULT_CONFIG,
    seed: Optional[int] = None,
    run: str = SELECTION_RUN,
) -> ProductSimulation:
    """Run the Monte Carlo for one candidate product.

    ``run`` names the random stream family. Two calls with the same seed and
    different ``run`` values are statistically independent.
    """
    seed = resolve_seed(seed)
    n = int(config.n_draws)
    price, price_source = resolve_price(product, config)
    posterior = conversion_posterior(
        profile.audience.followers,
        price,
        product.fit_score,
        profile.past_sales,
        config,
        product_type=product.type,
    )
    audience_centre = reach_centre(profile.audience, config)
    share_used, share_multiplier = segment_multiplier(
        profile.segment_share(product.target_segment), config
    )
    centre = audience_centre * share_multiplier
    sigma = reach_sigma(profile.audience, config)

    z = stream(seed, run, "reach", normalise_segment(product.target_segment)).standard_normal(n)
    reach = lognormal_reach(centre, sigma, z)

    capacity: Optional[int] = None
    notes: List[str] = []
    if product.type == "meeting":
        capacity = meeting_capacity(profile.constraints, config)
        if not profile.constraints.calls:
            notes.append("Not feasible: the creator said no to calls.")
        elif capacity == 0:
            notes.append("Not feasible: no hours available for calls.")
    feasible = capacity is None or capacity > 0

    weights = day_weights(config)
    if feasible:
        key = product.name.lower()
        # Beta(alpha, beta) built from two gammas on separate streams, and the
        # Poisson step on a third. A small change to an input (a slider moving)
        # then moves the draws smoothly instead of reshuffling them.
        gamma_a = stream(seed, run, "conversion-a", key).standard_gamma(posterior.alpha, size=n)
        gamma_b = stream(seed, run, "conversion-b", key).standard_gamma(posterior.beta, size=n)
        conversion = gamma_a / (gamma_a + gamma_b)
        rng = stream(seed, run, "sales", key)
        expected_sales = reach * conversion
        # Chance of a first sale, with the Poisson step integrated exactly:
        # P(sales >= 1 | reach, conversion) = 1 - exp(-reach x conversion).
        # Less noisy than counting draws, and the capacity cap cannot change it.
        p_sale = float(1.0 - np.mean(np.exp(-expected_sales)))
        daily = rng.poisson(expected_sales[:, None] * weights[None, :])
        cumulative = np.cumsum(daily, axis=1)
        uncapped_sales = cumulative[:, -1].copy()
        if capacity is not None:
            np.minimum(cumulative, capacity, out=cumulative)
    else:
        cumulative = np.zeros((n, config.fan_days), dtype=np.int64)
        uncapped_sales = np.zeros(n, dtype=np.int64)
        p_sale = 0.0

    sales = cumulative[:, -1].astype(float)
    revenue = sales * price
    hours = config.build_hours[product.type] + config.hours_per_sale[product.type] * sales

    return ProductSimulation(
        product=product,
        price=price,
        price_source=price_source,
        posterior=posterior,
        audience_reach_centre=audience_centre,
        segment_share_used=share_used,
        segment_multiplier=share_multiplier,
        reach_centre=centre,
        reach_sigma=sigma,
        capacity=capacity,
        feasible=feasible,
        reach=reach,
        sales=sales,
        revenue=revenue,
        hours=hours,
        uncapped_sales=uncapped_sales.astype(float),
        p_sale=p_sale,
        fan_chart=_fan_chart(cumulative * price),
        notes=notes,
    )


def metric_value(sim: ProductSimulation, metric: str) -> float:
    """Value of one ranking metric for a simulated product (higher is better)."""
    if metric == "p_sale":
        return sim.p_sale
    if metric == "ev":
        return sim.expected_revenue
    if metric == "ev_per_hour":
        return sim.revenue_per_hour
    if metric == "sharpe":
        return sim.sharpe_like
    raise ValueError(
        "unknown ranking metric %r: use one of %s" % (metric, ", ".join(RANKING_METRICS))
    )


def rank_simulations(
    sims: List[ProductSimulation], config: ModelConfig = DEFAULT_CONFIG
) -> List[ProductSimulation]:
    """Order simulations by the configured ranking metric, best first.

    Ties are broken by expected revenue per creator-hour. For the default
    metric (chance of a first sale) a tie means agreement to
    ``ranking_tie_decimals`` decimals. Infeasible products always go last.
    """
    metric = config.ranking_metric

    def key(sim: ProductSimulation):
        value = metric_value(sim, metric)
        if metric == "p_sale":
            value = round(value, config.ranking_tie_decimals)
        return (not sim.feasible, -value, -sim.revenue_per_hour, sim.product.name)

    return sorted(sims, key=key)


def resimulate_winners(
    profile: Profile,
    ranked: List[ProductSimulation],
    config: ModelConfig = DEFAULT_CONFIG,
    seed: Optional[int] = None,
) -> Dict[str, ProductSimulation]:
    """Re-simulate the top-ranked feasible products on an independent stream.

    Winner's curse correction (Smith and Winkler 2006): the estimates that won
    the ranking are biased upward by selection, so the winners get fresh
    estimates from draws that played no part in choosing them. Returns the
    fresh simulations keyed by product name.
    """
    seed = resolve_seed(seed)
    winners = [sim for sim in ranked if sim.feasible][: max(int(config.resimulate_top_n), 0)]
    return {
        sim.product.name: simulate_product(profile, sim.product, config, seed, run=CONFIRMATION_RUN)
        for sim in winners
    }


def simulate_profile(
    profile: Profile,
    config: ModelConfig = DEFAULT_CONFIG,
    seed: Optional[int] = None,
) -> List[ProductSimulation]:
    """Simulate every candidate product, ordered by the configured ranking metric."""
    seed = resolve_seed(seed)
    sims = [simulate_product(profile, product, config, seed) for product in profile.candidates]
    return rank_simulations(sims, config)
