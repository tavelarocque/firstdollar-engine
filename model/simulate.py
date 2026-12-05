"""Monte Carlo simulation of first-30-day revenue for each candidate product.

Per draw: reach ~ lognormal, conversion ~ Beta posterior, daily sales ~
Poisson(reach x conversion x day weight). The daily Poissons sum to
Poisson(reach x conversion), so the 30-day totals and the fan chart come from
the same draws and always agree.

Random streams are keyed by (seed, purpose, name). Reach draws are keyed by the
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
from .priors import DEFAULT_CONFIG, ModelConfig
from .profile import Audience, CandidateProduct, Constraints, Profile, normalise_segment

PERCENTILES = (10.0, 50.0, 90.0)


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
    """Expected 30-day reach: avg views per post x promotions x overlap discount."""
    return audience.avg_views_per_post * config.planned_promotions * config.overlap_discount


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
    reach_centre: float
    reach_sigma: float
    capacity: Optional[int]
    feasible: bool
    reach: np.ndarray
    sales: np.ndarray
    revenue: np.ndarray
    hours: np.ndarray
    uncapped_sales: np.ndarray
    fan_chart: Dict[str, List[float]] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    @property
    def revenue_per_hour_draws(self) -> np.ndarray:
        """Revenue per creator-hour, per draw."""
        return self.revenue / np.maximum(self.hours, 1e-9)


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
) -> ProductSimulation:
    """Run the Monte Carlo for one candidate product."""
    seed = resolve_seed(seed)
    n = int(config.n_draws)
    price, price_source = resolve_price(product, config)
    posterior = conversion_posterior(
        profile.audience.followers, price, product.fit_score, profile.past_sales, config
    )
    centre = reach_centre(profile.audience, config)
    sigma = reach_sigma(profile.audience, config)

    z = stream(seed, "reach", normalise_segment(product.target_segment)).standard_normal(n)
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
        rng = stream(seed, "product", product.name.lower())
        conversion = rng.beta(posterior.alpha, posterior.beta, size=n)
        daily = rng.poisson((reach * conversion)[:, None] * weights[None, :])
        cumulative = np.cumsum(daily, axis=1)
        uncapped_sales = cumulative[:, -1].copy()
        if capacity is not None:
            np.minimum(cumulative, capacity, out=cumulative)
    else:
        cumulative = np.zeros((n, config.fan_days), dtype=np.int64)
        uncapped_sales = np.zeros(n, dtype=np.int64)

    sales = cumulative[:, -1].astype(float)
    revenue = sales * price
    hours = config.build_hours[product.type] + config.hours_per_sale[product.type] * sales

    return ProductSimulation(
        product=product,
        price=price,
        price_source=price_source,
        posterior=posterior,
        reach_centre=centre,
        reach_sigma=sigma,
        capacity=capacity,
        feasible=feasible,
        reach=reach,
        sales=sales,
        revenue=revenue,
        hours=hours,
        uncapped_sales=uncapped_sales.astype(float),
        fan_chart=_fan_chart(cumulative * price),
        notes=notes,
    )


def simulate_profile(
    profile: Profile,
    config: ModelConfig = DEFAULT_CONFIG,
    seed: Optional[int] = None,
) -> List[ProductSimulation]:
    """Simulate every candidate product, sorted by expected revenue (highest first)."""
    seed = resolve_seed(seed)
    sims = [simulate_product(profile, product, config, seed) for product in profile.candidates]
    sims.sort(key=lambda s: (-float(s.revenue.mean()), s.product.name))
    return sims
