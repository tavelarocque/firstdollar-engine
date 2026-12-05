"""Two-product portfolio: combined distribution, Sharpe-like ratio, time split.

HEURISTIC, not an optimiser. Products aimed at the same segment share reach
draws (see simulate.py), so their revenues rise and fall together and the pair
is riskier than two independent bets. The ranking and the time split below are
simple rules of thumb borrowed from portfolio language. They are a reasonable
way to compare pairs, not a claim about the optimal allocation of a creator's
time.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import List, Optional, Tuple

import numpy as np

from .priors import DEFAULT_CONFIG, ModelConfig
from .profile import Profile, normalise_segment
from .simulate import ProductSimulation, resolve_seed, simulate_product


@dataclass(frozen=True)
class PairResult:
    """Combined outlook for launching two products in the same 30 days."""

    name_a: str
    name_b: str
    same_segment: bool
    correlation: float
    mean: float
    median: float
    p10: float
    p25: float
    p75: float
    p90: float
    std: float
    p_at_least_one_sale: float
    creator_hours: float
    revenue_per_creator_hour: float
    sharpe_like: float
    time_share_a: float
    time_share_b: float
    full_kelly_share_a: float


def kelly_time_split(
    per_hour_a: np.ndarray, per_hour_b: np.ndarray, config: ModelConfig = DEFAULT_CONFIG
) -> Tuple[float, float, float]:
    """Fractional Kelly-style split of creator time between two products.

    HEURISTIC. For each product, raw weight = edge / variance, where edge is
    the mean revenue per creator-hour and variance is its variance across
    draws. The full split normalises the two raw weights to sum to 1. The
    returned split moves only ``kelly_fraction`` (default one half) of the way
    from 50/50 toward the full split, then caps either product at
    ``kelly_cap`` (default 70%).

    Returns (share_a, share_b, full_share_a).
    """

    def raw_weight(draws: np.ndarray) -> float:
        edge = float(np.mean(draws))
        variance = float(np.var(draws))
        if edge <= 0:
            return 0.0
        if variance <= 0:
            return float("inf")
        return edge / variance

    raw_a, raw_b = raw_weight(per_hour_a), raw_weight(per_hour_b)
    if np.isinf(raw_a) and np.isinf(raw_b):
        full_a = 0.5
    elif np.isinf(raw_a):
        full_a = 1.0
    elif np.isinf(raw_b):
        full_a = 0.0
    elif raw_a + raw_b <= 0:
        full_a = 0.5
    else:
        full_a = raw_a / (raw_a + raw_b)
    share_a = 0.5 + config.kelly_fraction * (full_a - 0.5)
    share_a = min(max(share_a, 1.0 - config.kelly_cap), config.kelly_cap)
    return float(share_a), float(1.0 - share_a), float(full_a)


def evaluate_pair(
    sim_a: ProductSimulation, sim_b: ProductSimulation, config: ModelConfig = DEFAULT_CONFIG
) -> PairResult:
    """Combine two simulated products draw by draw.

    Both simulations must come from the same profile, seed and draw count, so
    that same-segment products line up on shared reach draws.

    Sharpe-like ratio: mean over standard deviation of combined revenue per
    creator-hour, across draws. Higher means more dependable income for the
    time spent. HEURISTIC.
    """
    if sim_a.revenue.shape != sim_b.revenue.shape:
        raise ValueError("both simulations must use the same number of draws")
    revenue = sim_a.revenue + sim_b.revenue
    hours = sim_a.hours + sim_b.hours
    per_hour = revenue / np.maximum(hours, 1e-9)
    std_per_hour = float(per_hour.std())
    sharpe = float(per_hour.mean() / std_per_hour) if std_per_hour > 0 else 0.0
    if sim_a.revenue.std() > 0 and sim_b.revenue.std() > 0:
        correlation = float(np.corrcoef(sim_a.revenue, sim_b.revenue)[0, 1])
    else:
        correlation = 0.0
    share_a, share_b, full_a = kelly_time_split(
        sim_a.revenue_per_hour_draws, sim_b.revenue_per_hour_draws, config
    )
    p10, p25, median, p75, p90 = np.percentile(revenue, [10, 25, 50, 75, 90])
    return PairResult(
        name_a=sim_a.product.name,
        name_b=sim_b.product.name,
        same_segment=normalise_segment(sim_a.product.target_segment)
        == normalise_segment(sim_b.product.target_segment),
        correlation=correlation,
        mean=float(revenue.mean()),
        median=float(median),
        p10=float(p10),
        p25=float(p25),
        p75=float(p75),
        p90=float(p90),
        std=float(revenue.std()),
        p_at_least_one_sale=float(np.mean((sim_a.sales + sim_b.sales) >= 1)),
        creator_hours=float(hours.mean()),
        revenue_per_creator_hour=float(revenue.mean() / max(hours.mean(), 1e-9)),
        sharpe_like=sharpe,
        time_share_a=share_a,
        time_share_b=share_b,
        full_kelly_share_a=full_a,
    )


def rank_pairs(
    sims: List[ProductSimulation], config: ModelConfig = DEFAULT_CONFIG
) -> List[PairResult]:
    """Evaluate every pair of feasible products, best Sharpe-like ratio first."""
    feasible = [s for s in sims if s.feasible]
    pairs = [evaluate_pair(a, b, config) for a, b in combinations(feasible, 2)]
    pairs.sort(key=lambda p: (-p.sharpe_like, -p.mean, p.name_a, p.name_b))
    return pairs


def best_pair(
    sims: List[ProductSimulation], config: ModelConfig = DEFAULT_CONFIG
) -> Optional[PairResult]:
    """The pair with the highest Sharpe-like ratio, or None with fewer than two products."""
    pairs = rank_pairs(sims, config)
    return pairs[0] if pairs else None


def simulate_pair(
    profile: Profile,
    name_a: str,
    name_b: str,
    config: ModelConfig = DEFAULT_CONFIG,
    seed: Optional[int] = None,
) -> PairResult:
    """Simulate two named candidate products together and evaluate the pair."""
    seed = resolve_seed(seed)
    by_name = {c.name.lower(): c for c in profile.candidates}
    try:
        product_a, product_b = by_name[name_a.lower()], by_name[name_b.lower()]
    except KeyError as exc:
        raise KeyError("no candidate product named %s" % exc)
    sim_a = simulate_product(profile, product_a, config, seed)
    sim_b = simulate_product(profile, product_b, config, seed)
    return evaluate_pair(sim_a, sim_b, config)
